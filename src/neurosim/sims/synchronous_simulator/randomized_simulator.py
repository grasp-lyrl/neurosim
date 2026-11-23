"""Wrapper around SynchronousSimulator with declarative domain randomization.

Provides :class:`RandomizedSimulator`, a thin wrapper that holds a *base*
settings dict and an optional randomization specification.  When
:meth:`randomize` is called it deep-copies the base settings, samples every
randomizable parameter, and applies them via
:meth:`~neurosim.sims.synchronous_simulator.simulator.SynchronousSimulator.reconfigure`
(reusing the visual backend context).  When no randomization config is supplied the
wrapper is a transparent pass-through.

The randomization config uses an explicit ``range`` / ``choices`` syntax.
"""

import copy
import glob
import yaml
import logging
import numpy as np
from typing import Any
from pathlib import Path
from dataclasses import dataclass, field

from neurosim.sims.synchronous_simulator.simulator import SynchronousSimulator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------


def _sample_value(spec: Any, rng: np.random.Generator) -> Any:
    """Resolve a single randomization spec to a concrete value.

    *spec* is one of:
    - ``{"range": [lo, hi]}`` -> ``rng.uniform(lo, hi)``
    - ``{"log_range": [lo, hi]}`` -> uniform in log, for scale parameters spanning decades
    - ``{"choices": [a, b, ...]}`` -> ``rng.choice(...)``
    - a list -> each entry resolved in turn, for vector parameters like the
      voltmeter's ``k1..k6``
    - any other value -> returned as-is (fixed override)
    """
    if isinstance(spec, list):
        return [_sample_value(item, rng) for item in spec]
    if isinstance(spec, dict):
        if "range" in spec:
            lo, hi = spec["range"]
            return float(rng.uniform(lo, hi))
        if "log_range" in spec:
            lo, hi = spec["log_range"]
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        if "choices" in spec:
            options = list(spec["choices"])
            idx = int(rng.integers(0, len(options)))
            return options[idx]
    return spec


def _apply_randomization_layer(
    target: dict[str, Any],
    overrides: dict[str, Any],
    rng: np.random.Generator,
) -> None:
    """Recursively walk *overrides* and apply sampled values into *target*.

    Leaf nodes that are ``{"range": ...}`` or ``{"choices": ...}`` dicts are
    sampled; plain dicts recurse; everything else is a fixed override.
    """
    for key, spec in overrides.items():
        if (
            isinstance(spec, dict)
            and not {"range", "log_range", "choices"} & spec.keys()
        ):
            if key not in target:
                target[key] = {}
            if isinstance(target[key], dict):
                _apply_randomization_layer(target[key], spec, rng)
            else:
                target[key] = _sample_value(spec, rng)
        else:
            target[key] = _sample_value(spec, rng)


def _seed_event_cameras(settings: dict[str, Any], seed: int) -> None:
    """Give each event camera its own noise stream, fresh every episode."""
    sensors = settings["visual_backend"].get("sensors", {}).values()
    for offset, sensor in enumerate(s for s in sensors if s["type"] == "event"):
        sensor["seed"] = seed + offset


@dataclass
class DomainRandomizationConfig:
    """Parsed representation of a ``domain_randomization`` YAML section.

    Two kinds of randomization, applied through different mechanisms (see
    :meth:`RandomizedSimulator.randomize`):

    * **scene + sensors** — expensive (Habitat reconfigure / scene reload);
      resampled only every :attr:`resample_every` episodes.
    * **trajectory** — cheap (rebuilt in-place on the loaded navmesh); resampled
      **every episode** with a **fresh seed** (so each episode flies a new path),
      plus optional param ranges (e.g. ``v_avg``) using the same ``range`` /
      ``choices`` grammar as sensors.

    Attributes:
        scenes: List of ``{"name": ..., "path": ...}`` dicts; one chosen per :meth:`sample`.
        scene_p: Per-scene draw probability, or ``None`` for uniform.
        sensors: Per-sensor-UUID dict of randomizable parameters. A key may list
            several UUIDs comma-separated (``"event_camera_1,depth_camera_1"``) to
            sample once and apply the same values to all of them.
        visual_backend: Randomizable keys of the ``visual_backend`` block itself, for
            what is not a sensor -- ``agent_height`` and friends.
        resample_every: Episodes between scene/sensor reconfigures (same meaning as
            the RL ``domain_randomization.resample_every``).
        trajectory: Optional per-param ``{range|choices}`` specs for the trajectory.

    A config may set ``scenes_glob`` (e.g. ``data/hm3d/*/*.basis.glb``) instead of (or
    in addition to) ``scenes``; :meth:`from_dict` expands it into ``scenes`` entries so
    a whole scene dataset can be referenced without enumerating paths. Because the
    expansion lives here, **every** consumer of a randomization dict — the online
    loader, the offline recorder, and direct ``RandomizedSimulator`` use — gets it.
    It may also be a ``{pattern: share}`` mapping, where a share may instead be
    ``{share, visual_backend}``: that glob's scenes apply its ``visual_backend`` after
    the common one (``scene_backends``).
    """

    scenes: list[dict[str, str]] = field(default_factory=list)
    scene_p: np.ndarray | None = None
    sensors: dict[str, dict[str, Any]] = field(default_factory=dict)
    visual_backend: dict[str, Any] = field(default_factory=dict)
    resample_every: int = 1
    trajectory: dict[str, Any] = field(default_factory=dict)
    scene_backends: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DomainRandomizationConfig":
        scenes = list(data.get("scenes", []))
        weights = [1.0] * len(scenes)
        globs = data.get("scenes_glob") or {}
        if isinstance(globs, str):
            globs = {globs: None}
        groups = {
            pattern: entry if isinstance(entry, dict) else {"share": entry}
            for pattern, entry in globs.items()
        }
        scene_backends = {}
        for pattern, group in groups.items():
            matched = sorted(glob.glob(pattern))
            if not matched:
                logger.warning("scenes_glob %r matched no files", pattern)
                continue
            share = group.get("share")
            scenes += [{"name": Path(p).stem.split(".")[0], "path": p} for p in matched]
            weights += [1.0 if share is None else share / len(matched)] * len(matched)
            if "visual_backend" in group:
                scene_backends.update(dict.fromkeys(matched, group["visual_backend"]))
            logger.info("scenes_glob %r -> %d scene(s)", pattern, len(matched))
        weighted = any(group.get("share") is not None for group in groups.values())
        # Two keys writing the same sensor param would silently last-writer-win
        sensors = dict(data.get("sensors", {}))
        owner: dict[tuple[str, str], str] = {}
        for key, params in sensors.items():
            names = set().union(*params["choices"]) if "choices" in params else params
            for uuid in (u.strip() for u in key.split(",")):
                for param in names:
                    prev = owner.setdefault((uuid, param), key)
                    if prev != key:
                        raise ValueError(
                            f"sensor randomization sets '{param}' for '{uuid}' from both "
                            f"'{prev}' and '{key}'; give each param exactly one key"
                        )
        return cls(
            scenes=scenes,
            scene_p=np.array(weights) / sum(weights) if weighted else None,
            sensors=sensors,
            visual_backend=dict(data.get("visual_backend", {})),
            resample_every=max(1, int(data.get("resample_every", 1))),
            trajectory=dict(data.get("trajectory", {})),
            scene_backends=scene_backends,
        )

    def sample(
        self,
        base_settings: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Return a new settings dict with scene, backend and sensor randomization applied.

        The *base_settings* dict is deep-copied before mutation. (Trajectory is
        handled separately by :meth:`sample_trajectory` / ``renew_trajectory``.)
        """
        settings = copy.deepcopy(base_settings)

        # First, so a scene or sensor draw below still has the last word.
        if self.visual_backend:
            _apply_randomization_layer(
                settings.setdefault("visual_backend", {}), self.visual_backend, rng
            )

        if self.scenes:
            # integers when unweighted, so existing seeds keep their scene sequences
            idx = (
                rng.integers(0, len(self.scenes))
                if self.scene_p is None
                else rng.choice(len(self.scenes), p=self.scene_p)
            )
            scene = self.scenes[int(idx)]["path"]
            settings.setdefault("visual_backend", {})["scene"] = scene
            if scene in self.scene_backends:
                _apply_randomization_layer(
                    settings["visual_backend"], self.scene_backends[scene], rng
                )

        if self.sensors:
            vb_sensors = settings.setdefault("visual_backend", {}).setdefault(
                "sensors", {}
            )
            for key, param_specs in self.sensors.items():
                # Sample once, then apply the *same* values to every UUID in a
                # comma-separated key ("a,b") -- for params that must agree across
                # sensors, e.g. a shared hfov keeping depth labels pixel-aligned
                # with the events. A plain single-UUID key is the 1-element case.
                # A group-level `choices` picks one whole parameter set per sample.
                if "choices" in param_specs:
                    options = param_specs["choices"]
                    param_specs = options[int(rng.integers(0, len(options)))]
                resolved: dict[str, Any] = {}
                _apply_randomization_layer(resolved, param_specs, rng)
                for uuid in (u.strip() for u in key.split(",")):
                    if uuid not in vb_sensors:
                        logger.warning(
                            "Randomization references sensor '%s' not present in base settings; skipping",
                            uuid,
                        )
                        continue
                    _apply_randomization_layer(vb_sensors[uuid], resolved, rng)

        return settings

    def sample_trajectory(self, rng: np.random.Generator) -> dict[str, Any]:
        """Sample trajectory overrides: always a fresh ``seed`` + any param ranges.

        ``rng`` should be the per-episode, deterministically-derived generator from
        :meth:`RandomizedSimulator.randomize` so the trajectory is reproducible and
        decoupled from scene/sensor sampling.
        """
        out: dict[str, Any] = {"seed": int(rng.integers(0, 2**31 - 1))}
        # (ignore a stray legacy ``reseed`` key if a config still carries one)
        params = {k: v for k, v in self.trajectory.items() if k != "reseed"}
        if params:
            _apply_randomization_layer(out, params, rng)
        return out


class RandomizedSimulator:
    """Wrapper around :class:`SynchronousSimulator` with domain randomization.

    When *randomization* is ``None`` (the default) the wrapper simply builds a
    ``SynchronousSimulator`` from *base_settings* and delegates every attribute
    access to it -- zero overhead, fully transparent.

    When a randomization config is provided, calling :meth:`randomize` samples
    new settings and reconfigures the inner simulator.

    Parameters
    ----------
    base_settings:
        Path to a YAML file **or** a raw settings ``dict``.
    randomization:
        Optional dict matching the ``domain_randomization`` schema (scenes,
        sensors, ``resample_every``, ``trajectory``).  ``None`` disables it.
    visualizer_disabled:
        Forwarded to ``SynchronousSimulator``.
    seed:
        Base entropy for the **deterministic** per-episode trajectory seed: each
        episode's trajectory is seeded from ``SeedSequence([seed, episode])``, so
        it is reproducible and independent of scene/sensor sampling. Distinct per
        producer (e.g. ``base_seed + worker_idx``) gives independent streams.
    """

    def __init__(
        self,
        base_settings: str | Path | dict[str, Any],
        randomization: dict[str, Any] | None = None,
        visualizer_disabled: bool = False,
        seed: int = 0,
    ):
        self._seed = int(seed)
        self._base_settings = self._load_settings(base_settings)
        self._rand_cfg: DomainRandomizationConfig | None = (
            DomainRandomizationConfig.from_dict(randomization)
            if randomization
            else None
        )
        self._viz_disabled = visualizer_disabled
        self.sim: SynchronousSimulator | None = None
        self._last_sampled_settings: dict[str, Any] | None = None

        self.build()

    @staticmethod
    def _load_settings(settings: str | Path | dict[str, Any]) -> dict[str, Any]:
        if isinstance(settings, dict):
            return copy.deepcopy(settings)
        path = Path(settings)
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    def build(self) -> None:
        """(Re-)build the simulator from base settings without randomization."""
        if self.sim is not None:
            self.sim.close()
        settings = copy.deepcopy(self._base_settings)
        vb = settings.setdefault("visual_backend", {})
        if not vb.get("scene"):
            pool = self._rand_cfg.scenes if self._rand_cfg else []
            if not pool:
                raise ValueError(
                    "visual_backend.scene is empty and randomization has no "
                    "scenes/scenes_glob to bootstrap the initial scene from."
                )
            vb["scene"] = pool[0]["path"]
        self._last_sampled_settings = settings
        self._episode = 0
        self.sim = SynchronousSimulator(
            settings, visualizer_disabled=self._viz_disabled
        )

    def randomize(self, rng: np.random.Generator) -> bool:
        """Advance one episode, resampling each part at its own cadence.

        Two fixed mechanisms (see :class:`DomainRandomizationConfig`):

        * **scene + sensors** — expensive; sampled and applied via
          ``reconfigure()`` only every ``resample_every`` episodes.
        * **trajectory** — cheap; if the sim has a ``trajectory`` block it is
          rebuilt **in-place every episode** via ``renew_trajectory`` (which also
          resets the sim clock for the new episode).

        Dynamics randomization is intentionally *not* handled here (it is
        object-level and owned by the RL vehicle abstraction).

        Args:
            rng: Generator driving the sampling.

        Returns:
            ``True`` iff a scene/sensor ``reconfigure`` happened this episode, so
            callers (e.g. the RL env) can re-derive spaces only when needed.
        """
        episode = self._episode
        self._episode += 1

        # Deterministic per-episode trajectory: seed from (base_seed, episode)
        # so it is reproducible and decoupled from scene/sensor sampling on
        # the shared `rng`.
        traj_rng = np.random.default_rng(np.random.SeedSequence([self._seed, episode]))
        overrides = (
            self._rand_cfg.sample_trajectory(traj_rng)
            if self._rand_cfg is not None
            else {"seed": int(traj_rng.integers(0, 2**31 - 1))}
        )

        rebuilt = False
        if self._rand_cfg is not None and episode % self._rand_cfg.resample_every == 0:
            settings = self._rand_cfg.sample(self._base_settings, rng)
            _seed_event_cameras(settings, overrides["seed"])
            self.sim.reconfigure(settings)
            self._last_sampled_settings = settings
            rebuilt = True

        if "trajectory" in self.sim.settings:
            self.sim.renew_trajectory(overrides)

        return rebuilt

    @property
    def last_sampled_settings(self) -> dict[str, Any] | None:
        """The settings dict used to build the current simulator instance."""
        return self._last_sampled_settings

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        sim = self.__dict__.get("sim")
        if sim is not None:
            return getattr(sim, name)
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}' "
            "(inner simulator not yet built)"
        )

    def close(self) -> None:
        """Close the inner simulator."""
        if self.sim is not None:
            self.sim.close()
            self.sim = None
