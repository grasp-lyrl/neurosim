"""NavMesh path generation utilities.

It provides:
- A baseline shortest-path query wrapper
- A non-shortest, quadrotor-friendly "interesting" path generator

The interesting path is generated via sampling random navigable points in the scene
and then creating shortest paths between them and adding desired yaws.
"""

import math
import random
import logging
import numpy as np
import magnum as mn

from rotorpy.trajectories.minsnap import MinSnap

logger = logging.getLogger(__name__)

YAW_RATE_MAX = 2 * np.pi
# rotorpy constrains yaw rate one-sided (v(dt/2) <= vmax, with no lower bound), so
# keyframes that merely approach the budget still make its QP infeasible, and it then
# returns None. Spend only half the budget to stay clear of that edge.
YAW_RATE_MARGIN = 0.5
# Fraction of a chunk's arc length that a hover split may wander from the even spacing.
SPLIT_JITTER = 0.5
# rotorpy's MinSnap drops waypoints this close but keeps their segment times and yaw, then
# indexes past the end, so points handed to it must be spaced wider.
MINSNAP_GAP = 0.1


def rate_limit_yaw(yaw_angles: np.ndarray, segment_times: np.ndarray) -> np.ndarray:
    """Clamp each yaw step to the turn YAW_RATE_MAX permits over that segment.

    Args:
        yaw_angles: unwrapped yaw per waypoint.
        segment_times: MinSnap's per-segment durations, ``seg_dist / v_avg``.
    """
    limited = np.asarray(yaw_angles, dtype=float).copy()
    budget = YAW_RATE_MARGIN * YAW_RATE_MAX * segment_times
    for i in range(1, len(limited)):
        step = limited[i] - limited[i - 1]
        limited[i] = limited[i - 1] + np.clip(step, -budget[i - 1], budget[i - 1])
    return limited


def find_shortest_path_points(pathfinder, start: np.ndarray, goal: np.ndarray):
    """Find shortest path points on a Habitat-Sim PathFinder.

    Returns (found, geodesic_distance, points).
    """
    import habitat_sim  # local import to avoid hard dependency at module import time

    sp = habitat_sim.ShortestPath()
    sp.requested_start = start
    sp.requested_end = goal
    found = pathfinder.find_path(sp)
    pts = np.array([np.array(p) for p in sp.points], dtype=np.float32)
    return found, float(sp.geodesic_distance), pts


def sample_minsnap_trajectory(
    traj, dt: float = 1.0 / 30.0
) -> tuple[np.ndarray, list[mn.Quaternion]]:
    """Sample a MinSnap trajectory at fixed time intervals."""
    # MinSnap.t_keyframes is the arrival times at waypoints.
    t_total = traj.t_keyframes[-1]
    # Ensure we don't include t_total or go beyond it due to float precision
    ts = np.arange(0, t_total - 1e-6, dt)

    points = []
    quats = []

    # Habitat gravity (Y up)
    g = np.array([0, -9.81, 0])

    for t in ts:
        flat = traj.update(t)
        pos = flat["x"]
        acc = flat["x_ddot"]
        yaw = flat["yaw"]

        points.append(pos)

        # Compute orientation from flatness
        # Thrust vector aligns with body up (Y in Habitat)
        # We assume the drone's "Up" axis aligns with the thrust vector (acc - g).
        t_vec = acc - g
        if np.linalg.norm(t_vec) < 1e-6:
            t_vec = np.array([0, 1, 0])

        y_cam = t_vec / np.linalg.norm(t_vec)

        # Desired forward direction based on yaw
        # Assuming yaw=0 means looking along +Z (Habitat convention with atan2)
        # forward_desired = [sin(yaw), 0, cos(yaw)]
        # This corresponds to rotation around Y.
        forward_desired = np.array([math.sin(yaw), 0, math.cos(yaw)])

        # X_cam (Right) = cross(forward_desired, Y_cam)
        # This ensures X is perpendicular to Up and roughly Right.
        x_cam = np.cross(forward_desired, y_cam)
        if np.linalg.norm(x_cam) < 1e-6:
            x_cam = np.array([1, 0, 0])
        x_cam /= np.linalg.norm(x_cam)

        # Z_cam (Backward) = cross(X_cam, Y_cam)
        # Camera looks -Z, so -Z should be Forward.
        z_cam = np.cross(x_cam, y_cam)

        # R = [x_cam, y_cam, z_cam]
        R = np.stack([x_cam, y_cam, z_cam], axis=1)

        # Convert to quaternion
        q = mn.Quaternion.from_matrix(mn.Matrix3(R))
        quats.append(q)

    return np.array(points), quats


def sample_random_navigable_point_with_height(
    pathfinder,
    max_retries: int = 100,
    margin: float = 0.35,
    max_height: float | None = None,
) -> np.ndarray | None:
    """Sample a random navigable point with random height and check navigability.

    The height is sampled above *that point's own floor*, not from the navmesh's
    global ``min_y``.

    Args:
        pathfinder: Habitat pathfinder instance
        max_retries: Number of retries before giving up
        margin: Clearance held above the local floor and below the ceiling (m)
        max_height: Ceiling for the flight band, measured above the local floor (m).

    Returns:
        A navigable point with random height, or None if unable to find one
    """
    # Get height bounds from pathfinder
    bounds = pathfinder.get_bounds()
    min_x, min_y, min_z = bounds[0]
    max_x, max_y, max_z = bounds[1]

    for _ in range(max_retries):
        # Sample x, z from navigable mesh
        point = np.array(pathfinder.get_random_navigable_point(), dtype=np.float32)
        if point[0] < min_x or point[0] > max_x:
            continue
        if point[2] < min_z or point[2] > max_z:
            continue

        # get_random_navigable_point returns the floor height at that point; fly
        # between it and the ceiling, keeping `margin` clear of both.
        floor_y = float(point[1])
        low = max(float(min_y) + margin, floor_y + margin)
        high = float(max_y) - margin
        if max_height is not None:
            high = min(high, floor_y + float(max_height))
        if high <= low:  # scene too short for the margin: use its middle
            low = high = 0.5 * (max(float(min_y), floor_y) + float(max_y))
        point[1] = random.uniform(low, high)

        # Check if navigable
        if pathfinder.is_navigable(point):
            return point

    return None


def densify_path(points: np.ndarray, max_dist: float = 2.0) -> np.ndarray:
    """
    Insert intermediate points if segments are too long.
    This helps MinSnap to have enough constraints.
    """
    if len(points) < 2:
        return points

    new_points = [points[0]]
    for i in range(len(points) - 1):
        p1 = points[i]
        p2 = points[i + 1]
        dist = np.linalg.norm(p2 - p1)
        if dist > max_dist:
            num_segments = int(np.ceil(dist / max_dist))
            for j in range(1, num_segments):
                alpha = j / num_segments
                new_points.append(p1 + alpha * (p2 - p1))
        new_points.append(p2)
    return np.array(new_points)


def heading_of(direction: np.ndarray) -> np.ndarray:
    """Yaw that points the camera along a dynamics-frame direction; it looks along (-sin yaw, cos yaw, 0)."""
    return np.arctan2(-direction[..., 0], direction[..., 1])


def calculate_smooth_yaw(points: np.ndarray, lookahead_dist: float = 1.0) -> np.ndarray:
    """Unwrapped yaw per point that looks at the path ``lookahead_dist`` ahead.

    Args:
        points: (N, 3) path in the dynamics frame, z up.
    """
    n_pts = len(points)
    yaw_angles = np.zeros(n_pts)

    for i in range(n_pts):
        # Find a point lookahead_dist away
        current_p = points[i]
        target_p = points[-1]  # Default to last point

        # Search forward for a point at least lookahead_dist away
        for j in range(i + 1, n_pts):
            dist = np.linalg.norm(points[j] - current_p)
            if dist >= lookahead_dist:
                target_p = points[j]
                break

        direction = target_p - current_p
        if np.linalg.norm(direction[:2]) < 1e-3:
            yaw_angles[i] = yaw_angles[i - 1] if i > 0 else 0.0
        else:
            yaw_angles[i] = heading_of(direction)

    return np.unwrap(yaw_angles)


def sample_waypoint_path(
    pathfinder,
    seed: int,
    target_length: float = 30.0,
    min_waypoint_distance: float = 2.0,
    max_waypoints: int = 100,
    start: np.ndarray | None = None,
    max_tries_per_waypoint: int = 100,
    max_height: float | None = None,
) -> tuple[np.ndarray, float]:
    """Sample the raw navmesh waypoint path that :func:`generate_interesting_traj` smooths.

    Split out from the trajectory builder so diagnostics can inspect the path even
    when the MinSnap solve downstream fails (see ``scripts/check_trajectories.py``).

    Args:
        pathfinder: Habitat pathfinder instance
        seed: Random seed for reproducibility
        target_length: Minimum total path length to achieve
        min_waypoint_distance: Minimum distance between sampled waypoints
        max_waypoints: Maximum number of waypoints to sample
        start: Starting point (if None, a random navigable point is used)
        max_tries_per_waypoint: Maximum tries per waypoint sampling

    Returns:
        ``(points, total_length)`` where ``points`` is the de-duplicated ``(N, 3)``
        path in Habitat coordinates and ``total_length`` is the accumulated geodesic
        length actually achieved (which may fall short of ``target_length``).
    """
    pathfinder.seed(seed)
    random.seed(seed)

    max_tries = max_tries_per_waypoint * max_waypoints

    if start is None:
        start = sample_random_navigable_point_with_height(
            pathfinder, max_height=max_height
        )
        if start is None:
            raise RuntimeError(
                "Unable to sample initial navigable point."
                "Are you just unlucky? Or is the navmesh broken?"
            )

    # Initialize path points with start and sample waypoints
    full_points_list = [start.reshape(1, 3)]
    current_pos = start
    total_length = 0.0
    num_tries = 0
    num_waypoints = 1

    while (
        total_length < target_length
        and num_waypoints < max_waypoints
        and num_tries < max_tries
    ):
        num_tries += 1

        # Sample a random navigable point with random height within bounds
        candidate = sample_random_navigable_point_with_height(
            pathfinder, max_height=max_height
        )

        # ensure candidate is valid and sufficiently far
        if (
            candidate is None
            or np.linalg.norm(candidate - current_pos) < min_waypoint_distance
        ):
            continue

        # Try to find a path to this candidate
        found, path_len, seg = find_shortest_path_points(
            pathfinder, current_pos, candidate
        )
        if found:
            if len(seg) > 1:
                # Densify the segment to ensure MinSnap has enough constraints
                seg = densify_path(seg, max_dist=1.5)
                # Skip the first point to avoid duplicates
                full_points_list.append(seg[1:])
            current_pos = candidate
            total_length += path_len
            num_waypoints += 1

    logger.info(
        f"Sampled {num_waypoints} waypoints with total length {total_length:.2f}"
    )

    full_path = np.concatenate(full_points_list, axis=0)

    logger.info(f"Generated raw path with {len(full_path)} points.")

    # Remove consecutive duplicates to avoid zero-duration segments in MinSnap
    if len(full_path) > 1:
        full_path_dedup = [full_path[0]]
        for i in range(1, len(full_path)):
            if np.linalg.norm(full_path[i] - full_path[i - 1]) > 1e-3:
                full_path_dedup.append(full_path[i])
        full_path = np.array(full_path_dedup)

    return full_path, total_length


class HoverMinSnap:
    """Min-snap segments separated by hovers: fly, stop, fly, stop, ...

    MinSnap zeroes velocity, acceleration and jerk at both endpoints and clips ``t`` into
    its own range, so holding a finished segment past its end is already an exact hover.
    Hovers sit between segments, so ``n`` segments hold ``n - 1`` of them.
    """

    def __init__(self, segments: list[MinSnap], hover_s: float):
        self.segments = segments
        self.hover_s = hover_s

        starts, keyframes, t = [], [], 0.0
        for segment in segments:
            starts.append(t)
            keyframes.append(segment.t_keyframes + t)
            t += float(segment.t_keyframes[-1]) + hover_s
        self.starts = np.array(starts)
        self.t_keyframes = np.concatenate(keyframes)
        self.duration = t - hover_s

    def update(self, t: float) -> dict:
        """Flat output at ``t``; inside a hover this is the previous segment held at its end."""
        i = max(int(np.searchsorted(self.starts, t, side="right")) - 1, 0)
        return self.segments[i].update(t - self.starts[i])


def rate_limited_profile(
    target: np.ndarray,
    step: float,
    rate_max: float,
    accel_max: float,
    gain: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Follow ``target`` as closely as a bounded turn allows, sample by sample.

    A first-order tracker whose rate and acceleration are clipped every step, which is
    what turns the cap into a bound: the output cannot exceed it however the target
    behaves. Returns ``(angle, rate, accel)`` on ``target``'s own grid.
    """
    angle_out = np.empty(len(target))
    rate_out = np.empty(len(target))
    accel_out = np.empty(len(target))

    angle, rate = float(target[0]), 0.0
    for i, want in enumerate(target):
        # Shortest way round, so a target that wrapped does not order a full turn.
        error = math.atan2(math.sin(want - angle), math.cos(want - angle))
        wanted_rate = np.clip(gain * error, -rate_max, rate_max)
        accel = np.clip((wanted_rate - rate) / step, -accel_max, accel_max)

        angle_out[i], rate_out[i], accel_out[i] = angle, rate, accel
        rate = float(np.clip(rate + accel * step, -rate_max, rate_max))
        angle += rate * step

    return angle_out, rate_out, accel_out


class RateLimitedYaw:
    """Wrap a trajectory, replacing its yaw with a profile that honours a rate cap.

    For a differentially flat quadrotor yaw is a free fourth output: nothing about where
    the vehicle goes depends on it. MinSnap still solves it as a polynomial through yaw
    keyframes, under a rate constraint rotorpy applies one-sided (``v(dt/2) <= vmax``,
    with no lower bound), so the cap it is handed is a request the polynomial may exceed
    between keyframes.

    Making it bounded instead: the solver's yaw becomes the target of
    :func:`rate_limited_profile`, and position passes through untouched. ``target`` maps
    the time grid to another heading to follow instead.
    """

    def __init__(
        self,
        traj,
        yaw_rate_max: float = np.pi / 2,
        yaw_accel_max: float | None = None,
        gain: float = 2.0,
        dt: float = 0.01,
        target=None,
    ):
        self.traj = traj
        self.yaw_rate_max = float(yaw_rate_max)
        self.times = self.yaw = self.rate = self.accel = None

        # A path MinSnap collapsed to a single waypoint never sets t_keyframes and holds
        # one pose for the whole episode, so there is no yaw to shape.
        if getattr(traj, "null", False) or not hasattr(traj, "t_keyframes"):
            return

        duration = float(traj.t_keyframes[-1])
        count = max(2, int(np.ceil(duration / dt)) + 1)
        self.times = np.linspace(0.0, duration, count)
        heading = (
            np.array([float(traj.update(float(t))["yaw"]) for t in self.times])
            if target is None
            else target(self.times)
        )

        self.yaw, self.rate, self.accel = rate_limited_profile(
            heading,
            step=float(self.times[1] - self.times[0]),
            rate_max=self.yaw_rate_max,
            accel_max=4.0 * self.yaw_rate_max
            if yaw_accel_max is None
            else float(yaw_accel_max),
            gain=gain,
        )

    def update(self, t: float) -> dict:
        """The wrapped flat output with yaw, yaw_dot and yaw_ddot taken from the profile."""
        out = dict(self.traj.update(t))
        if self.times is None:
            return out
        at = float(np.clip(t, self.times[0], self.times[-1]))
        out["yaw"] = float(np.interp(at, self.times, self.yaw))
        out["yaw_dot"] = float(np.interp(at, self.times, self.rate))
        out["yaw_ddot"] = float(np.interp(at, self.times, self.accel))
        return out

    def __getattr__(self, name):
        # t_keyframes, null, points, segments: everything else still comes from the
        # wrapped trajectory. Guard `traj` itself or this recurses before __init__ runs.
        if name == "traj":
            raise AttributeError(name)
        return getattr(self.traj, name)


def split_indices(path: np.ndarray, chunks: int, rng: np.random.Generator) -> list[int]:
    """Boundaries cutting ``path`` into ``chunks`` runs at jittered equal arc lengths.

    Consecutive runs share their boundary waypoint, so ``path[b[i] : b[i + 1] + 1]`` tiles
    the path and every join is continuous in position and yaw.
    """
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    )
    edges = np.arange(1, chunks) / chunks
    edges = edges + (rng.random(chunks - 1) - 0.5) * SPLIT_JITTER / chunks
    bounds = [0, *np.searchsorted(arc, edges * arc[-1]), len(path) - 1]
    assert np.all(np.diff(bounds) >= 1), (
        f"{chunks} chunks need {chunks + 1} waypoints spread wider than this path's "
        f"{len(path)}; lower `hovers` or raise `target_length`"
    )
    return bounds


def spaced_indices(points: np.ndarray, gap: float = MINSNAP_GAP) -> list[int]:
    """Indices of ``points`` with consecutive ones more than ``gap`` apart, keeping both ends."""
    keep = [0]
    for i in range(1, len(points) - 1):
        if (
            min(
                np.linalg.norm(points[i] - points[keep[-1]]),
                np.linalg.norm(points[i] - points[-1]),
            )
            > gap
        ):
            keep.append(i)
    return [*keep, len(points) - 1]


def build_minsnap(points: np.ndarray, yaw_angles: np.ndarray, v_avg: float) -> MinSnap:
    """One min-snap segment over ``points``, starting and ending at rest."""
    keep = spaced_indices(points)
    return MinSnap(
        points=points[keep],
        yaw_angles=np.asarray(yaw_angles)[keep],
        yaw_rate_max=YAW_RATE_MAX,
        poly_degree=7,
        yaw_poly_degree=7,
        v_max=3.0,
        v_avg=v_avg,
        v_start=np.zeros(3),
        v_end=np.zeros(3),
        verbose=False,
    )


def generate_interesting_traj(
    pathfinder,
    seed: int,
    target_length: float = 30.0,
    min_waypoint_distance: float = 2.0,
    max_waypoints: int = 100,
    v_avg: float = 1.0,
    start: np.ndarray | None = None,
    max_tries_per_waypoint: int = 100,
    coord_transform=None,
    episode_duration: float | None = None,
    hovers: int = 0,
    hover_s: float = 2.5,
    max_height: float | None = None,
    yaw_rate_max: float = np.pi / 2,
    max_attempts: int = 5,
) -> RateLimitedYaw:
    """Generate a longer trajectory by sampling distant waypoints and connecting them.

    Algorithm:
    1. Start at a random navigable point (or provided `start`).
    2. Sample waypoints that are at least `min_waypoint_distance` away from each other.
    3. Connect consecutive waypoints with shortest paths.
    4. Add random heights to waypoints while ensuring navigability.
    5. Smooth the combined path using MinSnap.

    Args:
        pathfinder: Habitat pathfinder instance
        seed: Random seed for reproducibility
        target_length: Minimum total path length to achieve
        min_waypoint_distance: Minimum distance between sampled waypoints
        max_waypoints: Maximum number of waypoints to sample
        v_avg: Average velocity for MinSnap trajectory
        start: Starting point (if None, a random navigable point is used)
        max_tries_per_waypoint: Maximum tries per waypoint sampling
        coord_transform: Optional coordinate transform function to apply to path points.
                         Useful to convert from visual sim to dynamics coordinate system.
        episode_duration: Episode length in seconds; warn when the trajectory is shorter.
        hovers: Pauses to hold between flight segments; 0 flies straight through.
        hover_s: Seconds held at each pause.
        max_height: Ceiling for the flight band above the local floor (m).
        yaw_rate_max: Hard cap on how fast the camera turns (rad/s), enforced by
            :class:`RateLimitedYaw` rather than asked of MinSnap.
        max_attempts: Fresh draws to try before giving up, since the min-snap solve can
            fail on a particular set of waypoints.

    Returns:
        A :class:`RateLimitedYaw` around a MinSnap, or around a HoverMinSnap when
        ``hovers`` is non-zero.
    """
    # A hover spends episode time without covering ground, so fly proportionally less.
    if hovers and episode_duration is not None:
        target_length = min(
            target_length, v_avg * (episode_duration - hovers * hover_s)
        )

    return first_built(
        lambda draw: _build_trajectory(
            pathfinder,
            seed=draw,
            target_length=target_length,
            min_waypoint_distance=min_waypoint_distance,
            max_waypoints=max_waypoints,
            v_avg=v_avg,
            start=start,
            max_tries_per_waypoint=max_tries_per_waypoint,
            coord_transform=coord_transform,
            episode_duration=episode_duration,
            hovers=hovers,
            hover_s=hover_s,
            max_height=max_height,
            yaw_rate_max=yaw_rate_max,
        ),
        seed,
        max_attempts,
    )


def first_built(build, seed: int, max_attempts: int):
    """``build(draw)`` for the first of ``max_attempts`` draws from ``seed`` that succeeds.

    rotorpy's min-snap QP does not always solve: it returns None and the constructor then
    walks off it. Which waypoints get sampled decides whether that happens, so a different
    draw is the fix. Raising here would take a producer down with it.
    """
    for attempt in range(max_attempts):
        draw = seed + attempt * 7919
        try:
            return build(draw)
        except Exception as exc:  # noqa: BLE001 - any solver failure is a reason to redraw
            logger.warning(
                "trajectory seed %d failed to build (%s: %s); redrawing",
                draw,
                type(exc).__name__,
                exc,
            )
    raise RuntimeError(
        f"no trajectory built for scene after {max_attempts} draws from seed {seed}"
    )


def _build_trajectory(
    pathfinder,
    *,
    seed: int,
    target_length: float,
    min_waypoint_distance: float,
    max_waypoints: int,
    v_avg: float,
    start,
    max_tries_per_waypoint: int,
    coord_transform,
    episode_duration: float | None,
    hovers: int,
    hover_s: float,
    max_height: float | None,
    yaw_rate_max: float,
):
    """One draw: sample a path, shape its yaw, and fit the min-snap through it."""
    full_path, _ = sample_waypoint_path(
        pathfinder,
        seed=seed,
        target_length=target_length,
        min_waypoint_distance=min_waypoint_distance,
        max_waypoints=max_waypoints,
        start=start,
        max_tries_per_waypoint=max_tries_per_waypoint,
        max_height=max_height,
    )

    if coord_transform is not None:
        full_path = coord_transform(full_path)
        logger.info("Applied inverse coordinate transform to path")

    # Calculate desired yaw angles for waypoints to look ahead
    yaw_angles = calculate_smooth_yaw(full_path, lookahead_dist=2.0)

    # MinSnap derives its own segment durations the same way, so these are the durations
    # the yaw keyframes have to turn within.
    segment_times = np.linalg.norm(np.diff(full_path, axis=0), axis=1) / v_avg
    yaw_angles = rate_limit_yaw(yaw_angles, segment_times)

    duration = float(segment_times.sum()) + hovers * hover_s
    if episode_duration is not None and duration < episode_duration:
        logger.warning(
            "Trajectory lasts %.1fs but the episode is %.1fs: MinSnap.update clips t, "
            "so the reference freezes at the last waypoint for the final %.1fs.",
            duration,
            episode_duration,
            episode_duration - duration,
        )

    if not hovers:
        return RateLimitedYaw(
            build_minsnap(full_path, yaw_angles, v_avg), yaw_rate_max=yaw_rate_max
        )

    bounds = split_indices(full_path, hovers + 1, np.random.default_rng(seed))
    segments = [
        build_minsnap(full_path[a : b + 1], yaw_angles[a : b + 1], v_avg)
        for a, b in zip(bounds[:-1], bounds[1:])
    ]
    assert not any(segment.null for segment in segments), (
        "a flight segment collapsed to one waypoint; MinSnap drops waypoints under 0.1m"
    )
    logger.info(
        "Trajectory: %d flight segments split by %d hovers of %.1fs",
        len(segments),
        hovers,
        hover_s,
    )
    return RateLimitedYaw(HoverMinSnap(segments, hover_s), yaw_rate_max=yaw_rate_max)
