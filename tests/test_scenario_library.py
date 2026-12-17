"""Unit tests for persistent ScenarioLibrary and eval_matrix traffic scenario support."""

import pytest

from roadworld.eval_matrix import grid
from roadworld.protocol import RequestError
from roadworld.scenario_library import ScenarioLibrary
from roadworld.traffic import default_plan


def _sample_traffic():
    from types import SimpleNamespace

    engine = SimpleNamespace(spawn=(0.0, 0.0, 0.0), yaw=0.0, route=None, height_at=lambda x, y: 0.0)
    return default_plan(engine)


def test_scenario_library_crud_and_persistence(tmp_path):
    root = tmp_path / "scenarios"
    lib = ScenarioLibrary(root)
    doc = _sample_traffic()
    sha = "a" * 64

    created = lib.create(
        dict(
            name="  Cutin Demo  ",
            desc="Lead car cuts in",
            tags=["cutin", "cutin", " safety "],
            world_id="lidar-031",
            world_version=sha,
            traffic=doc,
        )
    )
    assert created["id"].startswith("sc_")
    assert created["name"] == "Cutin Demo"
    assert created["tags"] == ["cutin", "safety"]
    assert "traffic" not in created
    assert created["npcs"] == len(doc["actors"])

    # Re-open from disk to confirm persistence.
    reopened = ScenarioLibrary(root)
    assert len(reopened.list()) == 1
    assert len(reopened.list(world_id="lidar-031")) == 1
    assert len(reopened.list(world_id="other")) == 0

    full = reopened.get(created["id"])
    assert full["traffic"]["duration_s"] == doc["duration_s"]

    reopened.delete(created["id"])
    assert reopened.list() == []
    with pytest.raises(RequestError) as exc:
        reopened.get(created["id"])
    assert exc.value.status == 404


def test_scenario_library_rejects_invalid_inputs(monkeypatch):
    lib = ScenarioLibrary(None)
    doc = _sample_traffic()
    with pytest.raises(RequestError):
        lib.create(dict(name="", world_id="w", world_version="a" * 64, traffic=doc))
    with pytest.raises(RequestError):
        lib.create(dict(name="ok", world_id="w", world_version="bad", traffic=doc))
    monkeypatch.setattr("roadworld.scenario_library.traffic.document", lambda d: dict(doc, variants=[{"id": "v1"}]))
    with pytest.raises(RequestError, match="variant"):
        lib.create(dict(name="ok", world_id="w", world_version="a" * 64, traffic=doc))


def test_eval_matrix_grid_accepts_traffic_scenario():
    doc = _sample_traffic()
    spec = {
        "schema": "roadworld.eval-matrix.v1",
        "worlds": [{"id": "w1", "version": "a" * 64}],
        "models": [{"id": "m1", "sha256": "b" * 64}],
        "scenarios": [
            {
                "id": "sc_1234567890ab",
                "scenario": "traffic",
                "path": "route",
                "offset_m": 0,
                "duration_s": 2.0,
                "traffic": doc,
                "world_id": "w1",
                "world_version": "a" * 64,
            }
        ],
    }
    rows = grid(spec)
    assert len(rows) == 1
