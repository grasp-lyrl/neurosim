"""Sequential validation: lanes cover exactly the frames the per-window loaders score, with the same windows."""

import numpy as np

from applications.f3_depth_training.data.sequences import cut_lanes


def scored_frames(lanes):
    return [(lane.recording, int(lane.ends[t]), frame) for lane in lanes for t, frame in lane.scored.items()]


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
