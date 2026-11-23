"""obstacle_orbit on apartment_1's navmesh (no GPU): obstacles found, arcs around them, caps, staying over the floor."""

from pathlib import Path

import numpy as np
import pytest

from neurosim.core.coord_trans import CoordinateTransform
from neurosim.core.trajectory.obstacle_orbit import (
    arc,
    generate_obstacle_orbit,
    obstacles,
    resample,
)

NAVMESH = Path("data/scene_datasets/habitat-test-scenes/apartment_1.navmesh")
TRANSFORM = CoordinateTransform("rotorpy_to_hm3d")
CAPS = {"speed_max": 2.5, "accel_max": 4.0, "yaw_rate_max": 0.8, "hover_s": 2.0}


def test_resample_spaces_points_evenly_and_keeps_the_ends():
    path = np.array(
        [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 2.0]]
    )

    points = resample(path, 0.5)

    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert np.allclose(points[[0, -1]], path[[0, -1]])
    assert gaps.max() <= 0.5 + 1e-9 and gaps.max() - gaps.min() < 0.3


@pytest.fixture(scope="module")
def pathfinder():
    habitat_sim = pytest.importorskip("habitat_sim")
    if not NAVMESH.exists():
        pytest.skip("apartment_1 navmesh not available")
    finder = habitat_sim.nav.PathFinder()
    finder.load_nav_mesh(str(NAVMESH))
    return finder


@pytest.fixture(scope="module")
def holes(pathfinder):
    return obstacles(
        pathfinder, max(range(pathfinder.num_islands), key=pathfinder.island_area)
    )


@pytest.fixture(scope="module")
def flights(pathfinder):
    return [
        [traj.update(float(t)) for t in np.arange(0.0, 30.0, 0.02)]
        for traj in (
            generate_obstacle_orbit(
                pathfinder, seed, TRANSFORM.inverse_transform_batch, 30.0, **CAPS
            )
            for seed in range(6)
        )
    ]


def stacked(flight, key):
    return np.array([flat[key] for flat in flight])


def test_obstacles_are_holes_one_can_circle(holes, pathfinder):
    assert holes, "found nothing free-standing in apartment_1"
    around = np.stack(
        [
            np.cos(np.arange(8) * np.pi / 4),
            np.zeros(8),
            np.sin(np.arange(8) * np.pi / 4),
        ],
        axis=1,
    )
    for centre, radius in holes:
        assert not pathfinder.is_navigable(centre, 0.3), (
            "an obstacle centre is open floor"
        )
        ring = [
            pathfinder.is_navigable(centre + (radius + 0.3) * d, 0.3) for d in around
        ]
        assert np.mean(ring) >= 0.25, "a wall was taken for an obstacle"


def test_arc_keeps_its_radius_around_the_obstacle(holes, pathfinder):
    rng = np.random.default_rng(0)
    arcs = [
        arc(pathfinder, rng, c + np.array([r + 1.0, 0.0, 0.0]), c, r) for c, r in holes
    ]
    flown = [(points, c, r) for points, (c, r) in zip(arcs, holes) if len(points) > 1]
    assert flown, "no obstacle in apartment_1 could be circled"
    for points, centre, radius in flown:
        distance = np.linalg.norm((points - centre)[:, [0, 2]], axis=1)
        assert np.ptp(distance) < 1e-6 and distance[0] > radius


def test_flight_starts_at_rest(flights):
    for flight in flights:
        assert np.linalg.norm(flight[0]["x_dot"]) < 1e-3


def test_flight_keeps_to_its_speed_and_yaw_caps(flights):
    for flight in flights:
        assert (
            np.linalg.norm(stacked(flight, "x_dot"), axis=1).max()
            <= CAPS["speed_max"] * 1.05
        )
        assert np.abs(stacked(flight, "yaw_dot")).max() <= CAPS["yaw_rate_max"] + 1e-6


def test_flight_stays_over_the_navmesh_in_its_height_band(flights, pathfinder):
    for flight in flights:
        habitat = TRANSFORM.transform_batch(stacked(flight, "x"))
        snapped = np.array([pathfinder.snap_point(p) for p in habitat])
        assert np.linalg.norm((habitat - snapped)[:, [0, 2]], axis=1).max() < 0.5, (
            "left the navmesh"
        )
        above = habitat[:, 1] - snapped[:, 1]
        assert above.min() > -0.2 and above.max() < 0.9, "left the (0, 0.7) m band"


def test_flight_is_deterministic(pathfinder):
    a, b = (
        generate_obstacle_orbit(
            pathfinder, 7, TRANSFORM.inverse_transform_batch, 20.0, **CAPS
        )
        for _ in range(2)
    )
    for t in (0.0, 4.4, 13.0):
        assert np.allclose(a.update(t)["x"], b.update(t)["x"])
        assert a.update(t)["yaw"] == b.update(t)["yaw"]
