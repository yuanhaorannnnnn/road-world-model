# Road package v2 · static contacts

Give the installed platform a parent directory containing one directory per world, each with a manifest.json. Use `python -m roadworld.api --worlds-dir /path/to/worlds` or `open_dynamics(world_path)`. Both paths read the same collision inputs. No scene code or component configuration is loaded.

Version 1 remains the road-only format. Set `schema_version` to 2 and extend the existing contact object with this field when both a static shell and boxes are needed. A v1 reader rejects this version to avoid reporting a drive without its obstacles.

```json
"static": {
  "shell": "static/shell.npz",
  "boxes": "static/fixtures.json",
  "inactive_ids": ["optional-object"]
}
```

Bind both relative paths in `derived_sha256`. The shell holds float vertices and zero-based integer triangles, both N × 3, with indices local to the shell. Use the road frame in metres (+Z up). The loader offsets the indices once. The road coverage grid alone supplies route heights and valid support. PhysX receives the combined mesh with the existing scene query masks.

Boxes are a JSON array. Each row supplies a unique string `id`, a string `kind`, a centre `center_m`, full positive dimensions `size_m` and a rotation `yaw_rad` around +Z. Inactive IDs must exist. Active IDs cannot overlap traffic. The built-in PhysX provider holds fixtures fixed, excludes them from traffic state and reports contacts with `other=fixture`, `fixture_id` and `fixture_kind`. This implementation uses the single-box profile for ego and actors. Other simulator providers are rejected for v2. Camera, LiDAR and material response still use their own inputs. Adding a collision shape alone does not add an observation.
