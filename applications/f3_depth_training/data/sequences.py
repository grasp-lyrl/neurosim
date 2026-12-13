"""Validation recordings played tick by tick, so a recurrent model is scored with its memory carried.

Each recording is cut into lanes, a burn-in of unscored ticks and then a stretch whose depth frames are
scored; those are exactly the frames, and windows, the per-window loaders score.
"""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ..nets import predict_full_frame_recurrent
from ..utils import mean_scores
from .m3ed import M3EDDepth
from .twin import TwinDepth

TICK_MS = 50


class Lane(NamedTuple):
    recording: tuple  # what the source's window() takes before the end: (flight, state) or (sequence,)
    group: str  # the scores average under this name: a twin state, or "m3ed"
    ends: np.ndarray  # [T] each tick's window end, ms
    scored: dict[int, int]  # tick -> the depth frame scored at it


def cut_lanes(
    recording: tuple, group: str, ends: np.ndarray, frames: dict[int, int], chunk: int, burn_in: int
) -> list[Lane]:
    """Lanes scoring `chunk` ticks each after `burn_in` ticks; the last is pulled back to full length."""
    tick_of = {int(end): i for i, end in enumerate(ends)}
    at = {tick_of[end]: frame for end, frame in frames.items()}
    lanes = []
    for a in range(0, len(ends), chunk):
        b = min(a + chunk, len(ends))
        start = max(0, a - burn_in if b - a == chunk else b - chunk - burn_in)
        scored = {t - start: frame for t, frame in at.items() if a <= t < b}
        if scored:
            lanes.append(Lane(recording, group, ends[start:b], scored))
    return lanes


def twin_lanes(source: TwinDepth, chunk: int, burn_in: int) -> list[Lane]:
    """Every flight of every state on a 50 ms tick grid, scoring the frames the twin loader keeps."""
    frames: dict[tuple, dict[int, int]] = {}
    for f, state, frame, end in source.index:
        frames.setdefault((f, state), {})[end] = frame
    lanes = []
    for (f, state), at in frames.items():
        ends = np.arange(TICK_MS, source.span_ms(f, state) + 1, TICK_MS)
        lanes += cut_lanes((f, state), state, ends, at, chunk, burn_in)
    return lanes


def m3ed_lanes(source: M3EDDepth, chunk: int, burn_in: int) -> list[Lane]:
    """Ticks on every LiDAR frame and halfway between, ~50 ms apart, scoring the frames M3ED keeps."""
    frames: dict[int, dict[int, int]] = {}
    for s, frame, end in source.index:
        frames.setdefault(s, {})[end] = frame
    lanes = []
    for s, at in frames.items():
        lidar = source.frame_ends_ms(s)
        lidar = lidar[(lidar >= source.window_ms) & (lidar <= source.span_ms(s))]
        ends = np.sort(np.concatenate([lidar, (lidar[:-1] + lidar[1:]) // 2]))
        lanes += cut_lanes((s,), "m3ed", ends, at, chunk, burn_in)
    return lanes


class LaneTicks(Dataset):
    """Lanes played side by side in fixed groups; item (group, tick) is that tick of every lane in it."""

    def __init__(self, source: TwinDepth | M3EDDepth, lanes: list[Lane], lanes_per_batch: int):
        self.source = source
        self.groups = [lanes[i : i + lanes_per_batch] for i in range(0, len(lanes), lanes_per_batch)]
        self.items = [
            (g, t) for g, group in enumerate(self.groups) for t in range(max(len(lane.ends) for lane in group))
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, int, list[tuple[int, str, Tensor]]]:
        """(events [N, 4], counts [lanes], tick, (slot, group, depth) per lane scored at this tick)."""
        g, t = self.items[i]
        windows, scored = [], []
        for slot, lane in enumerate(self.groups[g]):
            if t >= len(lane.ends):
                windows.append(torch.zeros(0, 4))
                continue
            windows.append(self.source.window(*lane.recording, int(lane.ends[t])))
            if t in lane.scored:
                scored.append((slot, lane.group, self.source.depth(lane.recording[0], lane.scored[t])))
        counts = torch.tensor([len(w) for w in windows], dtype=torch.int32)
        return torch.cat(windows), counts, t, scored


def build_lane_loader(source, lanes: list[Lane], cfg: dict) -> DataLoader:
    return DataLoader(
        LaneTicks(source, lanes, int(cfg.get("lanes_per_batch", 24))),
        batch_size=None,
        shuffle=False,  # ticks must arrive in order for the memory to mean anything
        num_workers=int(cfg.get("num_workers", 4)),
    )


@torch.no_grad()
def evaluate_lanes(model, loader: DataLoader, device, mode, height: int, width: int) -> dict[str, dict[str, float]]:
    """Per group, the mode's metrics and loss over its scored frames, memory carried through each lane."""
    frames: dict[str, list[dict[str, float]]] = {}
    for events, counts, tick, scored in loader:
        events, counts = events.to(device), counts.to(device)
        if tick == 0:
            state = model.initial_state(len(counts), device)
        fresh = torch.full((len(counts),), tick == 0, device=device)
        pred, state = predict_full_frame_recurrent(model, events, counts, state, fresh, height, width)
        for slot, group, depth in scored:
            target, mask = mode.target(depth.to(device).unsqueeze(0))
            frame = pred[slot : slot + 1].float()
            scores = mode.metrics(frame, target, mask)
            scores[mode.loss_fn.name] = mode.loss_fn(frame, target, mask).item()
            frames.setdefault(group, []).append(scores)
    return {group: mean_scores(scores) for group, scores in frames.items()}
