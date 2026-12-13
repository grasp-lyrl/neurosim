"""Unit tests for the OnlineDataLoader consumer path. No Habitat / producer.

The loader is built with ``start=False`` (no producer process); samples are fed
into ``loader.bus`` directly so the consumer + batcher + façade are exercised
without Habitat. The full producer-process path is covered by the gated Habitat
test.
"""

import itertools
import logging
import queue
import time

import numpy as np
import pytest

from neurosim.online_data import (
    SampleMeta,
    TimeAlignedSample,
    SampleSchema,
    OnlineDataLoader,
)

W = H = 4
SENSOR_CONFIGS = {
    "depth_1": {"type": "depth", "height": H, "width": W},
    "event_1": {"type": "event", "height": H, "width": W},
}


def _schema():
    return SampleSchema.from_sensor_configs(
        SENSOR_CONFIGS, anchor=["depth_1"], stream=["event_1"]
    )


def _sample(uid):
    n = uid + 1
    meta = SampleMeta(
        worker_id=0,
        spec_id=0,
        scene="s",
        seed=0,
        t_us=uid * 1000,
        window_us=1000,
        anchor_uuids=("depth_1",),
        episode_id=SampleMeta.make_episode_id(0, 0),
        step_idx=uid,
        is_first=uid == 0,
        is_last=False,
        sample_uid=uid,
    )
    sensors = {
        "depth_1": np.full((H, W), float(uid), np.float32),
        "event_1": {
            "x": np.arange(n, dtype=np.uint16),
            "y": np.zeros(n, np.uint16),
            "t": np.arange(n, dtype=np.uint64),
            "p": np.ones(n, np.uint8),
        },
    }
    return TimeAlignedSample(meta, sensors)


def test_loader_consumer_builds_batches():
    loader = OnlineDataLoader(
        _schema(), batch_size=2, base_settings=None, start=False, get_timeout=0.2
    )
    try:
        for i in range(4):
            loader.bus.put(_sample(i))
        batches = list(itertools.islice(loader, 2))
        assert len(batches) == 2
        b0 = batches[0]
        assert b0["depth_1"].shape == (2, H, W)
        counts, events = b0["event_1"]
        assert counts.tolist() == [1, 2]  # samples 0 and 1
        assert events.shape == (3, 4)
        assert b0.meta.sample_uid.tolist() == [0, 1]
        assert batches[1].meta.sample_uid.tolist() == [2, 3]
    finally:
        loader.close()


def test_sample_filter_drops_rows_and_keeps_batches_full():
    """A rejected sample is skipped, not counted -- batches stay batch_size."""
    loader = OnlineDataLoader(
        _schema(),
        batch_size=2,
        base_settings=None,
        start=False,
        get_timeout=0.2,
        sample_filter=lambda s: s.meta.sample_uid % 2 == 0,  # keep even uids
    )
    try:
        for i in range(8):
            loader.bus.put(_sample(i))
        batches = list(itertools.islice(loader, 2))
        assert [b["depth_1"].shape[0] for b in batches] == [2, 2]
        assert batches[0].meta.sample_uid.tolist() == [0, 2]
        assert batches[1].meta.sample_uid.tolist() == [4, 6]
    finally:
        loader.close()


def test_loader_close_idempotent_without_producer():
    loader = OnlineDataLoader(_schema(), batch_size=2, base_settings=None, start=False)
    loader.close()
    loader.close()  # no raise


def test_build_producer_specs():
    from neurosim.online_data import build_producer_specs

    specs = build_producer_specs(
        {"k": 1}, num_producers=8, gpu_ids=[0], base_seed=10, randomization={"d": 1}
    )
    assert len(specs) == 8
    assert [s.gpu_id for s in specs] == [0] * 8
    assert [s.seed for s in specs] == list(range(10, 18))
    assert [s.spec_id for s in specs] == list(range(8))
    assert all(s.randomization == {"d": 1} for s in specs)

    # GPU ids cycle across producers.
    multi = build_producer_specs({"k": 1}, num_producers=4, gpu_ids=[0, 1])
    assert [s.gpu_id for s in multi] == [0, 1, 0, 1]


def test_loader_context_manager():
    with OnlineDataLoader(
        _schema(), batch_size=1, base_settings=None, start=False, get_timeout=0.2
    ) as loader:
        loader.bus.put(_sample(0))
        batch = next(iter(loader))
        assert batch["depth_1"].shape == (1, H, W)


# --------------------------------------------------------------------------- #
# from_config: YAML/dict-driven construction (no producers spawned)
# --------------------------------------------------------------------------- #
def _config_dict():
    return {
        "simulator": {"sim_time": 1.0},
        "visual_backend": {
            "sensors": {
                "depth_1": {"type": "depth", "height": H, "width": W},
                "event_1": {"type": "event", "height": H, "width": W},
            }
        },
        "online_data": {
            "batch_size": 3,
            "num_producers": 2,
            "gpu_ids": [0],
            "base_seed": 5,
            "roles": {"anchor": ["depth_1"], "stream": ["event_1"]},
            "randomization": {"resample_every": 2},
        },
    }


def test_from_config_builds_schema_and_specs():
    loader = OnlineDataLoader.from_config(_config_dict(), start=False)
    try:
        assert loader.batch_size == 3
        # roles -> schema
        assert loader.schema.deliver_uuids() == ["depth_1", "event_1"]
        assert loader.schema.role_of("depth_1").value == "anchor"
        assert loader.schema.role_of("event_1").value == "stream"
        # knobs -> producer specs (no processes started)
        assert len(loader._specs) == 2
        assert [s.seed for s in loader._specs] == [5, 6]  # base_seed + i
        assert all(s.randomization == {"resample_every": 2} for s in loader._specs)
        # consumer path still works when fed directly
        for i in range(3):
            loader.bus.put(_sample(i))
        batch = next(iter(loader))
        assert batch["depth_1"].shape == (3, H, W)
    finally:
        loader.close()


def test_from_config_separate_base_settings(tmp_path):
    import yaml

    base = tmp_path / "settings.yaml"
    base.write_text(
        yaml.safe_dump(
            {
                "simulator": {"sim_time": 2.0},
                "visual_backend": {
                    "sensors": {"depth_1": {"type": "depth", "height": H, "width": W}}
                },
            }
        )
    )
    cfg = {
        "online_data": {
            "base_settings": str(base),
            "batch_size": 1,
            "roles": {"anchor": ["depth_1"]},
        }
    }
    loader = OnlineDataLoader.from_config(cfg, start=False)
    try:
        assert loader.schema.deliver_uuids() == ["depth_1"]
        assert loader._specs[0].base_settings["simulator"]["sim_time"] == 2.0
    finally:
        loader.close()


class _AliveProc:
    """Stand-in for a live producer process (no real spawn)."""

    def is_alive(self):
        return True


def test_stall_watchdog_warns_once_when_producers_alive_but_silent(caplog):
    loader = OnlineDataLoader(
        _schema(),
        batch_size=1,
        base_settings=None,
        start=False,
        get_timeout=0.0,
        stall_warn_s=0.05,
    )
    loader._procs = [_AliveProc()]  # alive -> not "all dead", so the watchdog path runs

    # Empty a few times (long enough to trip the watchdog), then deliver one sample.
    state = {"n": 0}
    sample = _sample(0)

    def fake_get(timeout=None):
        state["n"] += 1
        if state["n"] <= 3:
            time.sleep(0.03)  # let monotonic advance past stall_warn_s
            raise queue.Empty
        if state["n"] == 4:
            return sample
        raise queue.Empty  # deliver once; stay empty (so close()'s drain terminates)

    loader.bus.get = fake_get
    try:
        with caplog.at_level(logging.WARNING):
            batch = next(iter(loader))
        assert batch["depth_1"].shape == (1, H, W)
        warnings = [r.message for r in caplog.records if "still alive" in r.message]
        assert len(warnings) == 1  # one-time, not spammed
    finally:
        loader._procs = []  # avoid terminate() on the fake proc
        loader.close()


def test_stall_watchdog_disabled_when_zero(caplog):
    loader = OnlineDataLoader(
        _schema(),
        batch_size=1,
        base_settings=None,
        start=False,
        get_timeout=0.0,
        stall_warn_s=0.0,  # disabled
    )
    loader._procs = [_AliveProc()]
    state = {"n": 0}
    sample = _sample(0)

    def fake_get(timeout=None):
        state["n"] += 1
        if state["n"] <= 3:
            time.sleep(0.03)
            raise queue.Empty
        if state["n"] == 4:
            return sample
        raise queue.Empty  # deliver once; stay empty (so close()'s drain terminates)

    loader.bus.get = fake_get
    try:
        with caplog.at_level(logging.WARNING):
            next(iter(loader))
        assert not [r for r in caplog.records if "still alive" in r.message]
    finally:
        loader._procs = []
        loader.close()


def test_from_config_passes_randomization_through():
    # from_config forwards `randomization` verbatim to the producer specs; the
    # scenes_glob -> scenes expansion happens downstream in DomainRandomizationConfig
    # (so the loader AND the recorder both get it). See test_randomized_simulator.py.
    cfg = {
        "simulator": {"sim_time": 1.0},
        "visual_backend": {
            "sensors": {"depth_1": {"type": "depth", "height": H, "width": W}}
        },
        "online_data": {
            "batch_size": 1,
            "roles": {"anchor": ["depth_1"]},
            "randomization": {
                "resample_every": 5,
                "scenes_glob": "data/hm3d/*/*.basis.glb",
            },
        },
    }
    loader = OnlineDataLoader.from_config(cfg, start=False)
    try:
        rand = loader._specs[0].randomization
        assert rand["scenes_glob"] == "data/hm3d/*/*.basis.glb"  # passed through
        assert rand["resample_every"] == 5
    finally:
        loader.close()


def test_from_config_rejects_missing_block_and_anchor():
    import pytest

    with pytest.raises(ValueError, match="online_data"):
        OnlineDataLoader.from_config({"simulator": {}}, start=False)
    with pytest.raises(ValueError, match="anchor"):
        OnlineDataLoader.from_config(
            {"visual_backend": {"sensors": {}}, "online_data": {"batch_size": 1}},
            start=False,
        )


class _DeadProc:
    """Stand-in for a producer process that has exited."""

    def is_alive(self):
        return False


def _prefetch_loader(**kw):
    kw.setdefault("get_timeout", 0.05)
    return OnlineDataLoader(
        _schema(), batch_size=2, base_settings=None, start=False, **kw
    )


def test_prefetch_matches_inline_output():
    """Same batches, same order, whether or not a thread does the batching."""
    got = {}
    for prefetch in (0, 2):
        loader = _prefetch_loader(prefetch=prefetch)
        try:
            for i in range(6):
                loader.bus.put(_sample(i))
            got[prefetch] = [
                (b.meta.sample_uid.tolist(), b["event_1"][0].tolist())
                for b in itertools.islice(loader, 3)
            ]
        finally:
            loader.close()
    assert got[0] == got[2] == [([0, 1], [1, 2]), ([2, 3], [3, 4]), ([4, 5], [5, 6])]


def test_prefetch_disabled_starts_no_thread():
    loader = _prefetch_loader(prefetch=0)
    try:
        loader.bus.put(_sample(0))
        loader.bus.put(_sample(1))
        next(iter(loader))
        assert loader._prefetch_thread is None
    finally:
        loader.close()


def test_prefetch_reuses_one_thread_across_iters():
    """Each epoch calls iter(loader); that must resume, not race a second thread."""
    loader = _prefetch_loader()
    try:
        for i in range(8):
            loader.bus.put(_sample(i))
        first = list(itertools.islice(loader, 2))
        thread = loader._prefetch_thread
        second = list(itertools.islice(loader, 2))
        assert thread is loader._prefetch_thread and thread.is_alive()
        assert [b.meta.sample_uid.tolist() for b in first + second] == [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7],
        ]
    finally:
        loader.close()


def test_prefetch_stops_when_all_producers_die():
    """Dead producers end iteration instead of hanging the consumer."""
    loader = _prefetch_loader()
    loader._procs = [_DeadProc()]
    try:
        for i in range(2):
            loader.bus.put(_sample(i))
        batches = list(loader)  # terminates: bus drains, producers are dead
        assert [b.meta.sample_uid.tolist() for b in batches] == [[0, 1]]
    finally:
        loader._procs = []
        loader.close()


def test_prefetch_surfaces_consumer_exception():
    """A raising filter must reach the caller, not silently kill the thread."""
    boom = RuntimeError("filter blew up")

    def explode(_sample):
        raise boom

    loader = _prefetch_loader(sample_filter=explode)
    try:
        loader.bus.put(_sample(0))
        with pytest.raises(RuntimeError, match="filter blew up"):
            next(iter(loader))
    finally:
        loader.close()


def test_prefetch_close_joins_thread():
    loader = _prefetch_loader()
    loader.bus.put(_sample(0))
    loader.bus.put(_sample(1))
    next(iter(loader))
    thread = loader._prefetch_thread
    loader.close()
    assert not thread.is_alive()
    assert loader._prefetch_thread is None
    loader.close()  # idempotent


# --------------------------------------------------------------------------- #
# lane batcher selection
# --------------------------------------------------------------------------- #
def _specs(n: int):
    """`n` producer specs, enough for the loader to count producers."""
    from neurosim.online_data.loader import ProducerSpec

    return [ProducerSpec(base_settings={}, spec_id=i, seed=i) for i in range(n)]


def test_lane_batcher_selected_by_name():
    from neurosim.online_data.batcher import LaneBatcher

    loader = OnlineDataLoader(
        _schema(), batch_size=3, producers=_specs(3), batcher="lane", start=False
    )

    assert isinstance(loader.batcher, LaneBatcher)


def test_lane_batcher_requires_one_row_per_producer():
    with pytest.raises(ValueError, match="must equal num_producers"):
        OnlineDataLoader(
            _schema(), batch_size=2, producers=_specs(3), batcher="lane", start=False
        )


def test_lane_batcher_rejects_a_sample_filter():
    with pytest.raises(ValueError, match="gap in that lane"):
        OnlineDataLoader(
            _schema(),
            batch_size=3,
            producers=_specs(3),
            batcher="lane",
            sample_filter=lambda _: True,
            start=False,
        )


def test_shuffled_batcher_is_the_default():
    from neurosim.online_data.batcher import ShuffledBatcher

    loader = OnlineDataLoader(_schema(), batch_size=2, producers=_specs(3), start=False)

    assert isinstance(loader.batcher, ShuffledBatcher)


def _lane_loader(procs, **kwargs):
    loader = OnlineDataLoader(
        _schema(),
        batch_size=2,
        producers=[object(), object()],
        batcher="lane",
        start=False,
        get_timeout=0.0,
        **kwargs,
    )
    loader._procs = procs
    return loader


def _lane_feed(worker_id, steps):
    """A producer's own queue holding `steps`, then empty."""
    pending = iter(steps)

    def get(timeout=None):
        step = next(pending, None)
        if step is None:
            raise queue.Empty
        sample = _sample(step)
        sample.meta.worker_id = worker_id
        return sample

    return get


def test_lane_mode_gives_each_producer_its_own_share_of_the_bound():
    loader = _lane_loader([], bus_maxsize=32)
    try:
        assert [bus.maxsize for bus in loader._lane_buses] == [16, 16]
    finally:
        loader.close()


def test_lane_mode_takes_one_sample_from_each_producer_per_batch():
    loader = _lane_loader([_AliveProc(), _AliveProc()])
    loader._lane_buses[0].get = _lane_feed(0, [0, 1, 2])  # producer 0 is two steps ahead
    loader._lane_buses[1].get = _lane_feed(1, [0, 1])
    try:
        batches = loader._consume_lanes()
        first, second = next(batches), next(batches)
        assert list(first.meta.step_idx) == [0, 0] and list(second.meta.step_idx) == [1, 1], (
            "every batch must hold the next step of every lane, however far ahead one producer is"
        )
    finally:
        loader._procs = []
        loader.close()


def test_lane_mode_stops_when_a_producer_dies():
    loader = _lane_loader([_AliveProc(), _DeadProc()])
    loader._lane_buses[0].get = _lane_feed(0, [0])
    loader._lane_buses[1].get = _lane_feed(1, [])
    try:
        with pytest.raises(RuntimeError, match="producer 1 died"):
            next(iter(loader))
    finally:
        loader._procs = []
        loader.close()


def test_lane_mode_stops_when_a_live_producer_goes_silent():
    loader = _lane_loader([_AliveProc(), _AliveProc()], lane_timeout_s=0.05)
    loader._lane_buses[0].get = _lane_feed(0, [0])
    loader._lane_buses[1].get = _lane_feed(1, [])
    try:
        with pytest.raises(RuntimeError, match="producer 1 sent nothing"):
            next(iter(loader))
    finally:
        loader._procs = []
        loader.close()


def test_shuffled_mode_stops_when_one_of_several_producers_dies():
    loader = OnlineDataLoader(
        _schema(), batch_size=1, base_settings=None, start=False, get_timeout=0.0
    )
    loader._procs = [_AliveProc(), _DeadProc()]

    def fake_get(timeout=None):
        raise queue.Empty

    loader.bus.get = fake_get
    try:
        with pytest.raises(RuntimeError, match=r"producer\(s\) \[1\] died"):
            next(iter(loader))
    finally:
        loader._procs = []
        loader.close()
