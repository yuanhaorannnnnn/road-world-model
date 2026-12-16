"""A callback and a small gap cannot certify a lane registration."""

import math
import pytest

from roadworld.registration import validate_registration


def example():
    edges = {"left": 3.5, "divider": 0.0, "right": -3.5}
    samples = [
        dict(group=group, frame=i, edge=k, xyz_m=[x, y, 0], error_m=0.0)
        for i, group in enumerate(["fit", "check"])
        for k, y in edges.items()
        for x in [0.0, 10.0]
    ]
    lines = dict(
        samples=samples,
        heading_rad=0.0,
        intercepts_m=edges,
        held_out_points=6,
        unsupported_points=0,
        held_out_abs_p95_m=0.0,
        shifted_left_1m_abs_p95_m=1.0,
        lane_widths_m=[3.5, 3.5],
        frames_sha256={"0": "a", "1": "b"},
        held_out_by_edge={k: dict(n=2, abs_p95_m=0.0) for k in edges},
    )

    def run(gaps, events, digest):
        return dict(
            frames=[
                dict(
                    t=i + 1,
                    ego=[0.0],
                    npc=[0.0],
                    gap=gap,
                    brake=0.0,
                    throttle=0.0,
                    ego_rear_xy=[0.0, 0.0],
                    npc_rear_xy=[gap, 1.5 - i],
                )
                for i, gap in enumerate(gaps)
            ],
            trajectory_sha256=digest,
            events=[dict(type=k, time_s=v) for k, v in events.items()],
        )

    normal = run([8.0, 4.0, 3.0], {"below": 2.0, "cutin_trigger": 3.0, "cross": 3.0}, "a")
    brake = run([8.0, 7.0, 6.0], {"brake_applied": 1.0}, "b")
    shifted = run([8.0, 6.0, 3.0], {}, "s")["frames"]
    for row in shifted:
        row["npc_rear_xy"][1] += 1.0

    def cross(y):
        return dict(
            time_s=3.0,
            x_m=3.0,
            y_m=y,
            signed_distance_before_after_m=[0.5, -0.5],
            y_minus_interpolated_check_m=y,
        )

    digests = {"manifest.json": "world"}
    for k, d in [("approach", "a"), ("early_brake", "b")]:
        digests[k + ".csv"] = digests[k + "-repeat.csv"] = d
    return dict(
        version="world",
        dt=1.0,
        matched_prefix_samples=1,
        inputs=dict(threshold_m=5.0, early_brake_s=1.0),
        runs=dict(approach=normal, early_brake=brake),
        evidence=dict(
            digests=digests,
            registration=lines,
            shift_m=1.0,
            trigger_lag_s=1.0,
            shifted_trigger_s=3.0,
            shifted_lag_s=0.0,
            original=cross(-0.5),
            shifted=cross(0.5),
            shifted_track=[[t, 0, 0, 0] for t in [1.0, 2.0, 3.0]],
            shifted_measurements=shifted,
        ),
    )


def test_same_callback_can_have_different_physical_threshold_time():
    doc = example()
    assert validate_registration(doc) == doc
    assert doc["evidence"]["trigger_lag_s"] != doc["evidence"]["shifted_lag_s"]


@pytest.mark.parametrize(
    "change", ["prefix", "heading", "lag", "side", "error", "digest", "divider", "sample", "cross"]
)
def test_inconsistent_evidence_is_not_displayed(change):
    doc = example()
    evidence = doc["evidence"]
    if change == "prefix":
        doc["runs"]["early_brake"]["frames"][0]["gap"] += 1.0
    if change == "heading":
        evidence["registration"]["heading_rad"] = math.pi / 3
    if change == "lag":
        evidence["shifted_lag_s"] = 1.0
    if change == "side":
        evidence["shifted_measurements"][-1]["npc_rear_xy"][1] = 2.0
    if change == "error":
        evidence["original"]["y_minus_interpolated_check_m"] = 0.0
    if change == "digest":
        evidence["digests"]["early_brake-repeat.csv"] = "stale"
    if change == "divider":
        evidence["registration"]["held_out_by_edge"]["divider"]["n"] = 3
    if change == "sample":
        evidence["registration"]["frames_sha256"]["1"] = "a"
    if change == "cross":
        evidence["shifted"]["time_s"] = 1.0
    with pytest.raises(ValueError):
        validate_registration(doc)
