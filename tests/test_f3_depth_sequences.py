"""Sequential validation: lanes cover exactly the frames the per-window loaders score, with the same windows."""

import h5py
import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from applications.f3_depth_training.data import (
    TwinDepth,
    build_lane_loader,
    collate_frames,
    evaluate_lanes,
    evaluate_m3ed,
    twin_lanes,
)
from applications.f3_depth_training.data.sequences import LaneTicks, cut_lanes
from applications.f3_depth_training.nets import (
    EventFFDepthAnythingV2,
    RecurrentEventFFDepthAnythingV2,
    load_depth_weights,
    predict_full_frame,
)
from applications.f3_depth_training.utils import RelativeDepth, ScaleAndShiftInvariantLoss

W, H, SPAN_MS = 64, 48, 3050
F3_CONFIG = {
    "frame_sizes": [W, H, 50],
    "dims": [8, 12, 16],
    "convkernels": [3, 3, 3],
    "convdepths": [1, 1, 1],
    "convbtlncks": [2, 2, 2],
    "convdilations": [1, 1, 1],
    "dskernels": [5, 3, 3],
    "dsstrides": [4, 2, 2],
    "patch_size": 1,
    "use_upsampling": True,
    "upsampling_dims": 16,
    "multi_hash_encoder": {
        "coarsest_resolution": [4, 4, 1],
        "finest_resolution": [32, 18, 8],
        "levels": 2,
        "feature_size": 2,
        "log2_entries_per_level": 12,
    },
}
MODE = RelativeDepth(0.05, 1000.0, ScaleAndShiftInvariantLoss())


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    """One twin flight: depth every 100 ms, events at random times, as record_twin writes them."""
    root = tmp_path_factory.mktemp("twin") / "flight_f0"
    root.mkdir()
    rng = np.random.default_rng(0)
    ends = np.arange(100, SPAN_MS, 100, dtype=np.int32)
    with h5py.File(root / "depth.h5", "w") as out:
        out["depth"] = rng.uniform(0.5, 8.0, (len(ends), H, W)).astype(np.float16)
        out["t_ms"] = ends
        out["valid_frac"] = np.ones(len(ends), np.float32)
    t = np.sort(rng.integers(0, SPAN_MS * 1000, 20000))
    with h5py.File(root / "events_s.h5", "w") as out:
        out["x"] = rng.integers(0, W, len(t)).astype(np.uint16)
        out["y"] = rng.integers(0, H, len(t)).astype(np.uint16)
        out["t"] = t.astype(np.uint32)
        out["p"] = rng.integers(0, 2, len(t)).astype(np.uint8)
        out["ms_to_idx"] = np.searchsorted(t, np.arange(SPAN_MS + 1) * 1000, side="left").astype(np.uint64)
    return root


@pytest.fixture(scope="module")
def twin(flight):
    return TwinDepth([flight], ["s"], W, H, 50, stride=2, min_events=0)


def scored_frames(lanes):
    return [(lane.recording, int(lane.ends[t]), frame) for lane in lanes for t, frame in lane.scored.items()]


def test_every_frame_the_twin_loader_scores_is_scored_exactly_once(twin):
    want = sorted(((f, state), end, frame) for f, state, frame, end in twin.index)
    got = scored_frames(twin_lanes(twin, chunk=7, burn_in=3))
    assert sorted(got) == want, "a lane missed or repeated a frame the per-window loader scores"


def test_lanes_hold_their_burn_in_and_no_more():
    ends = np.arange(50, 1050, 50)  # 20 ticks
    frames = {int(e): i for i, e in enumerate(ends) if i % 3 == 0}
    lanes = cut_lanes(("r",), "g", ends, frames, chunk=6, burn_in=4)
    assert [len(lane.ends) for lane in lanes] == [6, 10, 10, 10], "the last lane must be pulled back to full length"
    assert all(min(lane.scored) >= min(4, int(lane.ends[0] // 50) - 1) for lane in lanes[1:])


def test_irregular_tick_ends_still_land_on_every_scored_frame():
    lidar = np.array([100, 199, 300, 401, 500])
    ends = np.sort(np.concatenate([lidar, (lidar[:-1] + lidar[1:]) // 2]))
    lanes = cut_lanes(("r",), "g", ends, {int(e): i for i, e in enumerate(lidar)}, chunk=4, burn_in=2)
    assert sorted(end for _, end, _ in scored_frames(lanes)) == lidar.tolist()


def test_a_lane_window_is_the_twin_loaders_window(twin):
    lanes = twin_lanes(twin, chunk=7, burn_in=3)
    ticks = LaneTicks(twin, lanes, lanes_per_batch=len(lanes))
    lane = lanes[1]
    t, frame = next(iter(lane.scored.items()))
    events, counts, _, scored = ticks[t]
    offsets = np.concatenate([[0], np.cumsum(counts.numpy())])
    window = events[offsets[1] : offsets[2]]
    i = next(i for i, (f, state, fr, end) in enumerate(twin.index) if fr == frame)
    assert torch.equal(window, twin[i].events), "the lane fed the model a different window than the loader"
    assert any(slot == 1 for slot, _, _ in scored)


def test_one_tick_lanes_score_what_the_per_window_evaluation_scores(twin, tmp_path):
    config = tmp_path / "f3.yml"
    config.write_text(yaml.safe_dump(F3_CONFIG))
    torch.manual_seed(0)
    recurrent = RecurrentEventFFDepthAnythingV2(str(config), {"size": 70, "encoder": "vits"}).eval()
    plain = EventFFDepthAnythingV2(str(config), {"size": 70, "encoder": "vits"}).eval()
    load_depth_weights(plain, {k: v for k, v in recurrent.state_dict().items() if "memory." not in k})

    lanes = twin_lanes(twin, chunk=1, burn_in=0)  # every lane is one fresh tick: no memory at all
    got = evaluate_lanes(recurrent, build_lane_loader(twin, lanes, {"num_workers": 0}), "cpu", MODE, H, W)["s"]
    frames = DataLoader(twin, batch_size=1, collate_fn=collate_frames)
    want = evaluate_m3ed(plain, frames, predict_full_frame, "cpu", MODE)
    for name, value in want.items():
        assert got[name] == pytest.approx(value, rel=1e-3, abs=1e-5), f"{name}: {got[name]} vs {value}"
