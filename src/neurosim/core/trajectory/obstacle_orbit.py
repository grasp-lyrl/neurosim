"""Obstacle orbits: arcs around a scene's obstacles joined by navmesh transits, the camera on the
obstacle or along the way."""

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from neurosim.core.trajectory.habitat_trajs import (
    RateLimitedYaw,
    find_shortest_path_points,
    first_built,
    heading_of,
)

RESAMPLE = 0.1
DT = 0.01
SMOOTH_S = 0.2
CLEARANCE = (0.2, 1.5)
SWEEP = (math.pi / 3, 2.0 * math.pi)
LOOK_AT_P = 0.6
STOP_P = 0.8
SLOW = (0.1, 0.5)
SLOW_P = 0.2


class SampledFlight:
    """Flat outputs interpolated from positions sampled every DT."""

    def __init__(self, times: np.ndarray, x: np.ndarray):
        self.times = times
        self.t_keyframes = times[[0, -1]]
        self.derivatives = [x]
        for _ in range(4):
            self.derivatives.append(np.gradient(self.derivatives[-1], DT, axis=0))

    def update(self, t: float) -> dict:
        at = float(np.clip(t, 0.0, self.times[-1]))
        x, v, a, j, s = (
            np.array([np.interp(at, self.times, d[:, i]) for i in range(3)])
            for d in self.derivatives
        )
        return {
            "x": x,
            "x_dot": v,
            "x_ddot": a,
            "x_dddot": j,
            "x_ddddot": s,
            "yaw": 0.0,
        }


def planar(angle) -> np.ndarray:
    return np.stack([np.cos(angle), np.zeros_like(angle), np.sin(angle)], axis=-1)


def resample(path: np.ndarray, spacing: float) -> np.ndarray:
    """Points evenly spaced along ``path``, ends included."""
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    )
    stations = np.linspace(0.0, arc[-1], int(np.ceil(arc[-1] / spacing)) + 1)
    return np.stack([np.interp(stations, arc, path[:, i]) for i in range(3)], axis=1)


def obstacles(pathfinder, floor: int, tries: int = 400) -> list:
    """(centre, radius) of navmesh holes that close again within 2.5 m: things to fly around, not walls."""
    found = []
    for _ in range(tries):
        start = pathfinder.get_random_navigable_point(island_index=floor)
        hit = pathfinder.closest_obstacle_surface_point(start, 2.0)
        inward = -np.array(hit.hit_normal) * [1.0, 0.0, 1.0]
        if not hit.hit_dist < 2.0 or np.linalg.norm(inward) < 0.5:
            continue
        edge, inward = np.array(hit.hit_pos), inward / np.linalg.norm(inward)
        steps = np.arange(0.1, 2.5, 0.05)
        width = next(
            (w for w in steps if pathfinder.is_navigable(edge + inward * w, 0.3)), None
        )
        if width is not None:
            found.append((edge + inward * width / 2, width / 2))
    kept = []
    for centre, radius in sorted(found, key=lambda hole: -hole[1]):
        if all(np.linalg.norm((centre - c)[[0, 2]]) > max(0.5, r) for c, r in kept):
            kept.append((centre, radius))
    return kept


def arc(pathfinder, rng, pos, centre, radius) -> np.ndarray:
    """An arc around the obstacle from the side ``pos`` is on, cut where it leaves the navmesh."""
    r = radius + rng.uniform(*CLEARANCE)
    start = math.atan2(pos[2] - centre[2], pos[0] - centre[0])
    sweep = rng.choice([-1.0, 1.0]) * rng.uniform(*SWEEP)
    points = centre + r * planar(
        start + np.linspace(0.0, sweep, int(abs(sweep) * r / RESAMPLE) + 2)
    )
    if not pathfinder.is_navigable(points[0], 0.3):
        return points[:0]
    for i in range(1, len(points)):
        reached = np.array(pathfinder.try_step_no_sliding(points[i - 1], points[i]))
        if np.linalg.norm((reached - points[i])[[0, 2]]) > 0.02:
            return points[:i]
    return points


def transit(pathfinder, pos, end):
    found, _, points = find_shortest_path_points(pathfinder, pos, end)
    return (
        resample(np.concatenate([[pos], points[1:-1], [end]]), RESAMPLE)
        if found
        else None
    )


def plan(pathfinder, rng, floor, flight_s: float, speed_max: float) -> list:
    """(points, focus or None, cruise) per leg: arcs around nearby obstacles, each reached by a transit."""
    holes = obstacles(pathfinder, floor)
    pos = np.array(pathfinder.get_random_navigable_point(island_index=floor))
    legs, planned = [], 0.0
    for _ in range(200):
        if planned >= flight_s:
            return legs
        shape = None
        if holes:
            distance = np.array([np.linalg.norm((c - pos)[[0, 2]]) for c, _ in holes])
            weight = 1.0 / np.maximum(distance, 1.0) ** 2
            centre, radius = holes[rng.choice(len(holes), p=weight / weight.sum())]
            shape = arc(pathfinder, rng, pos, centre, radius)
        if shape is None or len(shape) < 10:
            # Nothing to circle here, or too cramped to: fly somewhere nearby instead.
            centre = None
            near = pathfinder.get_random_navigable_point_near(
                pos, 5.0, island_index=floor
            )
            shape = transit(pathfinder, pos, np.array(near))
        approach = (
            transit(pathfinder, pos, shape[0])
            if shape is not None and len(shape) >= 10
            else None
        )
        if approach is None:
            continue
        for points in (approach, shape):
            if len(points) > 2:
                cruise = (
                    rng.uniform(*SLOW)
                    if rng.random() < SLOW_P
                    else rng.uniform(SLOW[1], speed_max)
                )
                legs.append(
                    (points, centre if rng.random() < LOOK_AT_P else None, cruise)
                )
                planned += len(points) * RESAMPLE / cruise
        pos = shape[-1]
    raise RuntimeError(f"no flight fits around {pos}")


def timing(path, cap, stops, rng, accel_max: float, hover_s: float):
    """Knot times and arc lengths at the capped speed, slowed for turns, stopping at ``stops``."""
    arc_m = np.arange(len(path)) * RESAMPLE
    direction = np.unwrap(np.arctan2(*np.gradient(path[:, [2, 0]], axis=0).T))
    curvature = np.abs(np.gradient(gaussian_filter1d(direction, 3.0), RESAMPLE))
    speed = np.minimum(cap, np.sqrt(accel_max / np.maximum(curvature, 1e-6)))
    speed[[0, *stops, -1]] = 0.0
    reach = 2.0 * accel_max * RESAMPLE
    for i in range(1, len(speed)):
        speed[i] = min(speed[i], math.sqrt(speed[i - 1] ** 2 + reach))
    for i in range(len(speed) - 2, -1, -1):
        speed[i] = min(speed[i], math.sqrt(speed[i + 1] ** 2 + reach))
    held = np.zeros(len(path))
    held[stops] = rng.uniform(0.2, hover_s, len(stops))
    # Start in a hover long enough that smoothing the positions leaves the start at rest.
    held[0] = 3.0 * SMOOTH_S
    hovers = np.concatenate([[0], stops])
    moving = np.cumsum(2.0 * RESAMPLE / (speed[:-1] + speed[1:]))
    leave = np.concatenate([[0.0], moving]) + np.cumsum(held)
    knot_t = np.concatenate([leave - held, leave[hovers]])
    order = np.argsort(knot_t, kind="stable")
    return knot_t[order], np.concatenate([arc_m, arc_m[hovers]])[order]


def build_obstacle_orbit(
    pathfinder,
    draw,
    coord_transform,
    episode_duration,
    height,
    speed_max,
    accel_max,
    yaw_rate_max,
    hover_s,
):
    rng = np.random.default_rng(draw)
    pathfinder.seed(draw)
    floor = max(range(pathfinder.num_islands), key=pathfinder.island_area)
    flight_s = episode_duration + 1.0
    legs = plan(pathfinder, rng, floor, flight_s, speed_max)
    path = np.concatenate([legs[0][0], *(points[1:] for points, _, _ in legs[1:])])
    leg_of = np.concatenate(
        [np.zeros(len(legs[0][0]), int)]
        + [np.full(len(points) - 1, k) for k, (points, _, _) in enumerate(legs) if k]
    )
    knots = np.arange(0, len(path) + 40, 40)
    # Smoothed after a running max, so the flight is up before a step instead of cutting its edge.
    floor = maximum_filter1d(path[:, 1], 21, mode="nearest")
    path[:, 1] = gaussian_filter1d(floor, 5.0, mode="nearest") + gaussian_filter1d(
        np.interp(np.arange(len(path)), knots, rng.uniform(*height, len(knots))),
        10.0,
        mode="nearest",
    )

    cap = np.array([legs[k][2] for k in leg_of])
    starts = np.flatnonzero(np.diff(leg_of)) + 1
    stops = starts[
        (rng.random(len(starts)) < STOP_P) & (starts > 1) & (starts < len(path) - 2)
    ]
    knot_t, knot_arc = timing(path, cap, stops, rng, accel_max, hover_s)
    times = np.arange(0.0, min(knot_t[-1], flight_s), DT)
    along = np.interp(times, knot_t, knot_arc) / RESAMPLE
    x = np.stack(
        [np.interp(along, np.arange(len(path)), path[:, i]) for i in range(3)], axis=1
    )
    x = gaussian_filter1d(coord_transform(x), SMOOTH_S / DT, axis=0, mode="nearest")
    flight = SampledFlight(times, x)

    velocity = flight.derivatives[1]
    moving = np.linalg.norm(velocity[:, :2], axis=1) > 0.1
    last = np.maximum.accumulate(np.where(moving, np.arange(len(times)), 0))
    last[: np.argmax(moving)] = np.argmax(moving)
    target = heading_of(velocity[last])
    sample_leg = leg_of[np.round(along).astype(int)]
    for k, (_, focus, _) in enumerate(legs):
        if focus is not None:
            at = sample_leg == k
            target[at] = heading_of(coord_transform(focus[None])[0] - x[at])
    target = np.unwrap(target)
    return RateLimitedYaw(
        flight,
        yaw_rate_max=yaw_rate_max,
        target=lambda grid: np.interp(grid, times, target),
    )


def generate_obstacle_orbit(
    pathfinder,
    seed,
    coord_transform,
    episode_duration,
    height=(0.0, 0.7),
    speed_max=2.0,
    accel_max=3.0,
    yaw_rate_max=1.0,
    hover_s=2.0,
    max_attempts=5,
):
    """An obstacle orbit in the dynamics frame; ``height`` is the flown point's band above the navmesh."""
    return first_built(
        lambda draw: build_obstacle_orbit(
            pathfinder,
            draw,
            coord_transform,
            episode_duration,
            height,
            speed_max,
            accel_max,
            yaw_rate_max,
            hover_s,
        ),
        seed,
        max_attempts,
    )
