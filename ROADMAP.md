# Road World Model Roadmap

[English](ROADMAP.md) · [简体中文](ROADMAP_zh.md) · [Product & Functional Architecture (中文)](docs/product-architecture.md) · [Project Overview](README.md) · [System Architecture](README.md#system-architecture)

**Ground autonomous driving evaluation and synthetic training data in high-fidelity reconstructions of real roads.**

Roadworld is built around two primary use cases grounded in high-fidelity real-world modeling: **closed-loop evaluation and verification of driving algorithms** (the primary driver of scene fidelity, scenario editing, model integration and root-cause replay), and **synthetic training data generation** as a first-class output of the exact same world, procedural editor and GPU/physics/sensor runtime—maximizing throughput, automatic ground-truth labeling and programmatic editability while relentlessly closing the realism gap.

[![Three-phase roadmap. Phase 1 focuses on high-fidelity worlds and closed-loop evaluation, Phase 2 advances editable scenes and four-axis fidelity, and Phase 3 delivers the synthetic data factory and closed-loop training flywheel.](docs/roadmap.png)](docs/roadmap.svg)

**Updated 2026-12-16 · Milestone 1.3 (4 open-weight models + causal forensics) & 2.3 (B3 compound collider + physical LiDAR) landed.** The `N×M×K` closed-loop evaluation matrix with 4 real open-weight driving models (`openpilot v0.10.0 / v0.11.0 / v1.0-big` + `TransFuser++ TFv5`, all on RTX 4090 GPU; [A2 guide](examples/task-a2.md)) and **Track B3** are live on `main`: compound multi-box PhysX colliders cut RTX 4090 close-pass traffic edge error from `29.0 px` to `6.71 px` (IoU `0.684 → 0.907`) and ego from `16.0 px` to `10.0 px` (IoU `0.711 → 0.833`), while the new world-agnostic physical LiDAR layer adds incidence-angle attenuation, material reflectance and deterministic raydrop (`hardware_calibrated: false`; [B3 guide](examples/task-b3.md)). Next up: **Track B2** (world-agnostic lane graph, signals, long-horizon driving and reactive traffic/VRU).

## What can I check today?

| Scope | Current Evidence | Open Questions & Gaps |
| --- | --- | --- |
| Public code | [Controller substitution](tests/test_components.py), [timing and branching](tests/test_runtime.py), [Model Hub & Synthesize tests](tests/test_task_a1.py), [batch forensics matrix](tests/test_task_a2.py), [compound collider & physical LiDAR](tests/test_task_b3.py), [6-DoF silhouette audit](tools/audit_physics_visual.py) | Milestones 1.2/1.3/2.3 core links, 4 open-weight model adapters, compound colliders and deterministic physical LiDAR pass automated and RTX 4090 checks; physical LiDAR remains an uncalibrated proxy and unseen-road blind tests remain open. |
| Public prototypes | [Consolidated Studio v2](web/index.html), [GPU task cameras](docs/gpu-camera.md), [Model Hub & Synthesize](examples/task-a1.md), [batch forensics](examples/task-a2.md), [compound collider & physical LiDAR](examples/task-b3.md), [traffic events](docs/traffic-events.md), [repair inspection](docs/repair-archive.md) | `./studio.sh --lab` exposes live `geometric / physical` LiDAR switching, Model Hub 5-condition probes, `N×M×K` causal matrices and GPU synthesis queues; urban lane topology/signals/VRU and off-trajectory generative repair remain next. |
| Local datasets | [Reconstruction and cross-road workflows](docs/lab-workflows.md), [7.03 km Zürich lakeshore district](docs/district.md) | Captured drives, 4 open-weight checkpoints, municipal survey files and prebuilt city worlds stay local; Zürich, Waymo 002/031/173 and synthetic worlds all share the same runtime and physical LiDAR layer. |
| Research targets | B2 world-agnostic lane topology/reactive traffic/VRU & long-horizon eval, B1 off-trajectory 1–6 m & actor-removal generative repair, 3.3 blind synthetic-data training gain validation | Requires single-RTX-4090 guarded long-horizon traffic, held-out off-trajectory realism audits and unseen real-road blind tests. |

## 01　High-Fidelity Worlds & Closed-Loop Evaluation

**Deliver a unified dual-source real-world foundation, a consolidated studio and traceable closed-loop policy evaluation.** Large-scale real-city 3D modeling (Path A) and vehicle-capture neural reconstruction (Path B) carry equal weight and compile into the same versioned world asset for any pluggable driving model.

| Milestone | Verification Criteria |
| --- | --- |
| 1.1　Dual-source modeling & unified world standard | Package visual appearance (PBR city meshes / 3DGS / calibrated reprojection), physical contact surfaces, semantic topology and fidelity provenance under one SHA-256 world contract. Consolidate held-out view, lane-marking, coverage and repair audits inside `Worlds`. |
| 1.2　Consolidated workspace & first-class model hub | Replace 20+ fragmented pages with `Worlds`, `Studio`, `Evaluate` and `Synthesize`. Elevate human, rule-based, in-process Python and external HTTP/gRPC trained models to first-class entities with built-in sensor-pathway checks (blackout camera / withheld LiDAR) to detect shortcut policies. |
| 1.3　Batch evaluation matrix & root-cause replay | Run `N worlds × M scenarios × K models` through a layered evaluation funnel; report completions, interruptions and unsupported starts separately. Drill into any divergence with synchronized forks, paired-camera pixel comparisons and the full "observation → command → actuation delay → physical response" chain, exportable as offline auditable bundles. |

**Exit criteria**　A researcher can switch seamlessly between reconstructed real cities and captured road segments, attach a trained driving model for batch closed-loop testing, trace every failure back to its sensor and physical cause, and see explicit scope limits.

## 02　Editable Scenes & Four-Axis Fidelity

**Deliver an interactive 3D world where all four realism pillars advance together.** Rather than trading off one aspect of realism for another, visual fidelity, off-trajectory repair, physical sensors and reactive urban traffic advance in parallel.

| Milestone | Verification Criteria |
| --- | --- |
| 2.1　Unified scene editing & off-trajectory repair | Unify 3D/top-down scenario editing and parametric variation templates in `Studio → Compose`. For 1–6 m lateral deviations and actor removal, pair offline progressive 3D distillation with mask-locked low-noise single-step repair, labeling direct observation, cross-view recovery, generated fill and unknown pixels while auditing false fills and downstream detector drift on held-out views. |
| 2.2　Urban lane topology & reactive traffic flow | Add full junction lane topology and traffic-signal state machines; integrate lightweight reactive multi-agent traffic models (real-time on a single RTX 4090) guarded by lane/PhysX constraints to prevent 20–60 s drift; add articulated pedestrian/cyclist VRUs; provide causal-subgraph rollouts and failure-honest aggressiveness controls to avoid optimistic bias. |
| 2.3　Physical sensor & dynamics coupling | Drive camera and LiDAR extrinsics directly from PhysX 6-DoF chassis pitch/roll; model real lens distortion, exposure and delivery latency; upgrade geometric LiDAR with rolling-shutter timestamps, material intensity and raydrop; run automated visual-vs-physical silhouette alignment audits so cameras and collisions never silently diverge. |

**Exit criteria**　Applying the same parametric edit (earlier cut-in, occluder removal, lighting or traffic shift) across multiple roads produces consistent updates across cameras, LiDAR, tire contact and surrounding traffic, without repair artifacts silently flipping policy rankings.

## 03　Synthetic Data Factory & Training-Evaluation Flywheel

**Deliver synthetic data generation as a first-class platform output and prove training gains through blind closed-loop tests.** Reuse the same worlds, `Compose` variation recipes and GPU/physics/sensor kernel to scale programmatic data generation and automatically verify whether synthetic data improves real policies.

| Milestone | Verification Criteria |
| --- | --- |
| 3.1　Programmatic variations & zero-cost multi-modal labels | Sweep off-trajectory poses, long-tail interactions, traffic density, lighting/appearance and camera rigs via `Synthesize` or the equivalent headless CLI; batch-render synchronized multi-view RGB, physical LiDAR, metric depth, 2D/3D boxes, instance/semantic segmentation, optical flow, trajectories and topology ground truth. |
| 3.2　Fidelity guardrails & strict dataset lineage | Attach per-pixel provenance/confidence masks and view-support telemetry to every frame to filter high-hallucination samples; isolate train, validation and blind test splits by road and capture source, tracking world hashes, variation recipes and generator versions. |
| 3.3　Independent blind validation of training gains | Freeze models before and after synthetic-data training; compare closed-loop rankings, regressions and confidence intervals on unseen real roads and held-out captures, listing rank flips, failures, interruptions and low-support cases separately. |

**Exit criteria**　An independent reviewer can trace a reported training improvement back to the exact synthetic data recipe and world assets, and verify the gain on unseen roads. Simulation results remain explicitly scoped; on-road safety requires separate real-world validation.

## Quality across all three phases

- **Four-axis fidelity & anti-shortcut discipline**　Audit visual modeling, generative repair, physical sensors and reactive traffic independently. Separate task-camera frames delivered to driving policies from offline presentation renders. Never claim closed-loop SOTA from open-loop metrics or PSNR/FID alone.
- **Runtime latency & batch throughput**　Track moving 4K camera latency (P50, P95, P99, slow frames, VRAM) and synthetic batch rendering throughput while preserving single-RTX-4090 accessibility. Match tasks, fields of view and delivery paths before comparing engines.
- **Unified spatial workflow & auditability**　Keep world hashes, timestamps, random seeds and variation recipes traceable across `Worlds`, `Studio`, `Evaluate` and `Synthesize`. Published samples must remain reproducible outside the development environment.

## Changes

| Date | Progress | Next Evidence |
| --- | --- | --- |
| 2026-12-16 | Landed Track B3 (Phase 2.3): compound multi-box PhysX colliders cut RTX 4090 close-pass traffic P95 from `29.0 px` to `6.71 px` (IoU `0.684 → 0.907`) and ego `16.0 → 10.0 px` while removing hood/trunk false contacts; added world-agnostic physical LiDAR reflectance + deterministic raydrop (`POST /api/lidar/mode` + Studio v2 UI) and verified `TFv5 CUDA` closed-loop divergence on Waymo `lidar-031`. | Track B2 world-agnostic lane graph, traffic signals, initial-speed/route-target injection and reactive traffic + VRU. |
| 2026-12-16 | Merged & pushed `7f0b2d8` (Milestone 1.3): `N×M×K` batch evaluation matrix, offline HTML/ZIP causal reports, and 4 real open-weight models (`openpilot v0.10.0 / v0.11.0 / v1.0-big` + `TransFuser++ TFv5`, full RTX 4090 GPU). | Track B3 compound colliders & physical LiDAR layer. |
| 2026-12-16 | Merged & pushed `cd1e1c0`: four-workspace Teenage Engineering Studio v2, local Model Hub (`/api/models/*` & 5-condition probe), Synthesize batch kernel & verifier (`/api/synthesize/jobs` + CLI), and rigid 6-DoF mount + RTX 4090 silhouette audit. | Milestone 1.3 batch evaluation matrix + real open-weight driving models (`openpilot` pair + `TransFuser++`) with causal divergence reports. |
| 2026-12-16 | Repositioned platform around high-fidelity real-world modeling, closed-loop policy evaluation and first-class synthetic data generation; published [product architecture](docs/product-architecture.md) and refreshed bilingual roadmap & diagrams. | Consolidated four-workspace studio prototype; connect trained driving models and record closed-loop input/output traces. |
| 2026-12-16 | Integrated [studio](docs/studio.md), GPU task cameras, traffic editing, 7.03 km Zürich district tools and repair review on `main` (`5991a94`). | Consolidate 20+ fragmented pages and launch four-axis fidelity & synthetic data pipelines. |

Update both languages, evidence links and diagrams whenever milestones, results or boundaries change. Mark a capability as publicly delivered only when backed by public code or reproducible public evidence.
