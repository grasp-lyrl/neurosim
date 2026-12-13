"""Real Vicon flights replayed through the sim twin of the flight lab, as a fixed validation set.

Each flight directory holds the true depth once (`depth.h5`) and one event file per calibrated sensor state
(`events_<state>.h5`), all rendered along the real Vicon trajectory, so every state sees identical frames.
"""

import logging
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .m3ed import DepthFrame, collate_frames

logger = logging.getLogger(__name__)


class TwinDepth(Dataset):
    """Every depth frame of every flight, once per sensor state, with the window of events that ends at it."""

    def __init__(
        self,
        flights: list[str | Path],
        states: list[str],
        width: int,
        height: int,
        window_ms: int,
        stride: int = 1,
        min_events: int = 500,
        min_valid: float = 0.3,
    ):
        self.flights = [Path(f) for f in flights]
        self.states = states
        self.width, self.height, self.window_ms = width, height, window_ms
        self.index: list[tuple[int, str, int, int]] = []  # flight, state, depth frame, window end
        self._open: dict[tuple[int, str], h5py.File] = {}
        self._depth: dict[int, h5py.File] = {}
        for f, root in enumerate(self.flights):
            with h5py.File(root / "depth.h5", "r") as gt:
                ends = gt["t_ms"][:]
                valid = gt["valid_frac"][:]
            for state in states:
                with h5py.File(root / f"events_{state}.h5", "r") as ev:
                    ms = ev["ms_to_idx"][:]
                kept = 0
                for i in range(0, len(ends), stride):
                    end = int(ends[i])
                    if end < window_ms or end >= len(ms) or valid[i] < min_valid:
                        continue
                    if ms[end] - ms[end - window_ms] < min_events:
                        continue
                    self.index.append((f, state, i, end))
                    kept += 1
                logger.info("%s %s: %d of %d frames", root.name, state, kept, len(range(0, len(ends), stride)))

    def _events(self, f: int, state: str) -> h5py.File:
        if (f, state) not in self._open:
            self._open[(f, state)] = h5py.File(self.flights[f] / f"events_{state}.h5", "r")
        return self._open[(f, state)]

    def _truth(self, f: int) -> h5py.File:
        if f not in self._depth:
            self._depth[f] = h5py.File(self.flights[f] / "depth.h5", "r")
        return self._depth[f]

    def __len__(self) -> int:
        return len(self.index)

    def window(self, f: int, state: str, end_ms: int) -> Tensor:
        """The events of one state's flight in the window ending at `end_ms`, normalized [N, 4]."""
        ev = self._events(f, state)
        i0, i1 = int(ev["ms_to_idx"][end_ms - self.window_ms]), int(ev["ms_to_idx"][end_ms])
        window = np.empty((i1 - i0, 4), np.float32)
        window[:, 0] = ev["x"][i0:i1] / self.width
        window[:, 1] = ev["y"][i0:i1] / self.height
        window[:, 2] = (end_ms * 1000 - ev["t"][i0:i1].astype(np.float64)) / (self.window_ms * 1000)
        window[:, 3] = ev["p"][i0:i1]
        return torch.from_numpy(window)

    def depth(self, f: int, frame: int) -> Tensor:
        return torch.from_numpy(self._truth(f)["depth"][frame].astype(np.float32))

    def span_ms(self, f: int, state: str) -> int:
        """The last millisecond a window of this state's flight can end at."""
        with h5py.File(self.flights[f] / f"events_{state}.h5", "r") as ev:
            return len(ev["ms_to_idx"]) - 1

    def __getitem__(self, i: int) -> DepthFrame:
        f, state, frame, end_ms = self.index[i]
        return DepthFrame(self.window(f, state, end_ms), self.depth(f, frame))


def build_twin_loader(cfg: dict, width: int, height: int, window_ms: int) -> DataLoader | None:
    """The `data.twin` config block -> a validation loader, or None when it is absent."""
    flights = cfg.get("flights", [])
    if not flights:
        return None
    dataset = TwinDepth(
        flights,
        list(cfg.get("states", ["live"])),
        width,
        height,
        window_ms,
        int(cfg.get("stride", 1)),
        int(cfg.get("min_events", 500)),
        float(cfg.get("min_valid", 0.3)),
    )
    return DataLoader(
        dataset,
        batch_size=int(cfg.get("batch", 8)),
        shuffle=False,  # a fixed set is only comparable in a fixed order
        num_workers=int(cfg.get("num_workers", 4)),
        collate_fn=collate_frames,
        pin_memory=True,
    )
