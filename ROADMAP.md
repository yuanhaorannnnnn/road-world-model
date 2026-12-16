# Road World Model roadmap

[English](ROADMAP.md) · [简体中文](ROADMAP_zh.md) · [Project overview](README.md) · [System architecture](README.md#system-architecture)

**Would the new driving policy still handle a car merging half a second earlier?**

We want researchers to start with one recorded drive, branch at the same instant, and compare the recording with two policy versions. At the first divergence, they should be able to inspect what the vehicle sensed, what the policy commanded and how the vehicle responded. Where the recording leaves a gap, the report should say which conclusions remain open.

[![Three phases. Reproduction is the current focus. Editing and interaction are in prototyping. Learning and validation are research goals.](docs/roadmap.png)](docs/roadmap.svg)

**Updated 2026-12-16 · Phase 1 is the current focus.** The [studio](README.md#quickstart) includes a world library, driving and branch inspection. The two-model comparison is on hold pending comparable trained models. A/B paths and version labels in the figure illustrate the intended workflow. Phase 2 includes prototypes for traffic and repair. Phase 3 remains research.

## What can I check today?

| Scope | Evidence | Open questions |
| --- | --- | --- |
| Public code | [Controller substitution](tests/test_components.py), [timing and branching](tests/test_runtime.py), [normal approach and early braking](tools/verify_esmini_cutin.py), [registration tests](tests/test_waymo_cutin.py) | These checks cover individual steps. A full experiment also needs the relevant physics libraries and road assets. |
| Public prototypes | [GPU task cameras](docs/gpu-camera.md), [traffic events](docs/traffic-events.md), [path following and IDM](docs/traffic-motion.md), [repair inspection](docs/repair-archive.md) | Generate the three sample roads with `./studio.sh --lab`. The two repair examples are synthetic. Real sensor calibration and recovery behind persistent occlusions need separate validation. |
| Local datasets | [Reconstruction and cross-road experiments](docs/lab-workflows.md), [Zürich](docs/district-build.md) | Captured drives, model weights, municipal source packages and prebuilt worlds are external inputs. |
| Research goals | Multiple plausible futures, a path from failures to training, policy ranking across roads | Evaluation sets need to be frozen and tested on data held out from development. |

## 01　Reproduce

**Show researchers where two driving models first make different decisions.** Hold the recording and sensor conditions fixed when swapping models. Vary the scene in a separate comparison so readers can distinguish a model change from an environment change.

| Milestone | Test |
| --- | --- |
| 1.1　Import a recorded drive | Pin the road, calibration, sensors, policy, random seeds and clock settings. Check synchronization, flag missing inputs and preserve the original record. |
| 1.2　Connect a driving model | Pin the model and preprocessing versions. Record the inputs the model received, the commands it issued and the actuation delay. |
| 1.3　Explain version differences | Branch from a common history. Trace the first differing observation, command, actuation and physical response. Inspect images, positions, speeds and events at matching timestamps. |

**Supporting checks**　Repeating a run, offsetting a map or withholding a sensor can help diagnose a confounder. The [cut-in experiment](tools/verify_waymo_cutin.py) records event timing separately from the lateral difference to a held-out lane marking. Users supply their own captured data and manual annotations locally.

**Exit test**　A researcher can connect a model, trace a decision to its inputs and the resulting vehicle response, and see the limits of the evidence.

## 02　Edit and react

**Deliver a 3D workspace for changing a condition and inspecting the response.** Reuse the same drive, remove a vehicle obscuring a lane marking, then move the cut-in half a second earlier.

| Milestone | Test |
| --- | --- |
| 2.1　Edit roads and individual assets | Distinguish direct observations, cross-view recovery, generated hypotheses and unknown regions on vehicles, markings and road surfaces. Use withheld views to inspect false fills and missed repairs. Keep every edit reversible. |
| 2.2　Make traffic respond | Compare log replay, rule-based following and learned policies. Change the ego vehicle's actions, inspect when the following vehicle reacts and keep unrelated traffic as a control. Extend to junctions, signals and pedestrians. |
| 2.3　Check one shared world | Check the same edit across cameras, per-beam LiDAR timestamps, contact surfaces and trajectories. Identify appearance-only changes. Test geometry, shadows, occlusion and dynamics independently. |

**Exit test**　Repeat the edit across roads. A reviewer can determine which objects changed, which agents reacted and whether a different repair method reverses the comparison between driving policies.

## 03　Learn and validate

**Deliver experiments that test whether a model improved.** Explore several plausible outcomes of a failure, keep adverse results and trace how each example enters training and evaluation.

| Milestone | Test |
| --- | --- |
| 3.1　Roll out alternative futures | Vary actions, traffic intent and visibility from a common history. Report error, coverage and uncertainty over time. Check that objects persist through long occlusions and extreme maneuvers. |
| 3.2　Learn from failures | Separate training, development and blind evaluation by road and capture source. Link each derived sample to the event, edits, generator version and usage history. |
| 3.3　Validate improvements independently | Freeze both versions. Compare rankings, regressions and confidence intervals on unseen roads and independent recordings. Report rank reversals, failures, interruptions and incomparable runs separately. |

**Exit test**　An independent reviewer can trace a reported improvement back to the evidence and test it on held-out data. Simulation claims remain scoped to the experiment. Real-world safety requires separate validation.

## Quality across all three phases

- **3D fidelity**　Inspect viewpoints away from the capture path, moving object boundaries and temporal stability. Evaluate the sensor images delivered to the controller separately from presentation renders.
- **Runtime**　Measure moving 4K camera latency from request to controller receipt. Record P50, P95, P99, slow frames and GPU memory. Separate cold starts, long routes and competing workloads. Match the task, field of view and delivery path before comparing engines.
- **Research workflow**　Keep the road version, timestamp and selected actor traceable from world selection through editing, driving, branching and export. Have someone outside development reproduce the provided sample.

## Changes

| Date | Progress | Next evidence |
| --- | --- | --- |
| 2026-12-16 | Added the [studio](docs/studio.md), GPU camera sources, traffic editing and repair review. | Connect trained driving models and trace model inputs and outputs. |
| 2026-12-16 | [Published cut-in and registration tools](https://github.com/yuanhaorannnnnn/road-world-model/commit/dfc5d924271226d7608b058333b7df8b4d69a6b1) and established the three phases. | Recorded drive inputs and model outputs. The two-model comparison is on hold. |

Update both languages, evidence links and this log when a milestone, result or limitation changes. Refresh both figures when phase status changes. Mark a feature as publicly delivered only when public code or reproducible public evidence supports it.
