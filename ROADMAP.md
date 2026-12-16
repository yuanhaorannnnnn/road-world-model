# Road World Model Roadmap

[English](ROADMAP.md) · [简体中文](ROADMAP_zh.md) · [Product & Functional Architecture (中文)](docs/product-architecture.md) · [Project Overview](README.md) · [System Architecture](README.md#system-architecture)

**Ground autonomous driving evaluation and synthetic training data in high-fidelity reconstructions of real roads.**

Roadworld is built around two primary use cases grounded in high-fidelity real-world modeling: **closed-loop evaluation and verification of driving algorithms** (the primary driver of scene fidelity, scenario editing, model integration and root-cause replay), and **synthetic training data generation** as a first-class output of the exact same world, procedural editor and GPU/physics/sensor runtime—maximizing throughput, automatic ground-truth labeling and programmatic editability while relentlessly closing the realism gap.

[![Three-phase roadmap. Phase 1 focuses on high-fidelity worlds and closed-loop evaluation, Phase 2 advances editable scenes and four-axis fidelity, and Phase 3 delivers the synthetic data factory and closed-loop training flywheel.](docs/roadmap.png)](docs/roadmap.svg)

**Updated 2026-12-16 · Repositioned around fidelity, evaluation and synthetic data.** The [product and functional architecture](docs/product-architecture.md) is now pinned: large-scale real-city 3D modeling and vehicle-capture neural reconstruction are equal peers behind one unified world contract, and the workbench will consolidate 20+ fragmented pages into four spatial workspaces (`Worlds`, `Studio`, `Evaluate`, `Synthesize`). The two-model comparison report remains on hold pending comparable trained policies; Phase 2 traffic and repair prototypes exist, and Phase 3 synthetic data production is now a first-class architectural pillar.

## What can I check today?

| Scope | Current Evidence | Open Questions & Gaps |
| --- | --- | --- |
| Public code | [Controller substitution](tests/test_components.py), [timing and branching](tests/test_runtime.py), [normal approach vs. early braking](tools/verify_esmini_cutin.py), [registration tests](tests/test_waymo_cutin.py) | Individual checks verify core links; full policy evaluation requires local physics builds, road assets and trained driving models. |
| Public prototypes | [GPU task cameras](docs/gpu-camera.md), [traffic events](docs/traffic-events.md), [path following and IDM](docs/traffic-motion.md), [repair inspection](docs/repair-archive.md) | `./studio.sh --lab` generates three synthetic worlds. Frontend consolidation into four workspaces, physical LiDAR modeling and batch synthetic data pipelines are not yet shipped. |
| Local datasets | [Reconstruction and cross-road workflows](docs/lab-workflows.md), [7.03 km Zürich lakeshore district](docs/district.md) | Captured drives, trained weights, municipal survey files and prebuilt city worlds remain external local inputs; district and single-segment UIs are not yet unified. |
| Research targets | Off-trajectory generative repair, urban topology and reactive traffic, physical multi-modal sensors, synthetic data factory and blind validation | Requires single-RTX-4090 reproducible negative controls, policy ranking stability tests and held-out unseen road evaluation. |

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
| 2026-12-16 | Repositioned platform around high-fidelity real-world modeling, closed-loop policy evaluation and first-class synthetic data generation; published [product architecture](docs/product-architecture.md) and refreshed bilingual roadmap & diagrams. | Consolidated four-workspace studio prototype; connect trained driving models and record closed-loop input/output traces. |
| 2026-12-16 | Integrated [studio](docs/studio.md), GPU task cameras, traffic editing, 7.03 km Zürich district tools and repair review on `main` (`5991a94`). | Consolidate 20+ fragmented pages and launch four-axis fidelity & synthetic data pipelines. |

Update both languages, evidence links and diagrams whenever milestones, results or boundaries change. Mark a capability as publicly delivered only when backed by public code or reproducible public evidence.
