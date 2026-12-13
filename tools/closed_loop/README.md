# SparseDrive + Street Gaussians ego closed-loop demo

This bridge runs the released SparseDrive Stage 2 model against your reconstructed
Waymo 002 scene. At each step, rendered observations produce a new 3-second plan.
A pure-pursuit controller executes 0.5 seconds using a kinematic bicycle model.
The resulting simulated ego pose determines the next rendered observation.
The controller recomputes a speed-dependent lookahead every 50 ms within that
execution interval. The path stays fixed in the initial vehicle frame for that
policy update, preventing a nearby relative target from moving with the car.

The reference-frame implementation now supports an explicit virtual sensor
forward offset. It converts sensor-position plans into vehicle-reference plans
before execution and audits the requested navigation branch on every inference.
The latest three-camera six-second A/B runs reduced rightward deviation from
11.02/12.25/12.75 m to 4.02/4.18/4.94 m across three starts, while substantial
speed underestimation and route deviation remain. See the final section below.

## Model and scene

- Public planning checkpoint, approximately 1.03 GB
  <https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage2.pth>
- Scene config `/home/wenggongyu/sg_run/configs/example/waymo_train_002_12gb.yaml`
- Scene checkpoint `output/waymo_full_exp/waymo_train_002_12gb/trained_model/iteration_30000.pth`
- Model Python `/home/wenggongyu/sparsedrive_bridge/venv/bin/python`
- Renderer Python `/home/wenggongyu/miniconda3/envs/sg/bin/python`

The model environment inherits existing scientific packages from the renderer's
Python through a separate venv. Its Torch, torchvision and OpenMMLab packages are
installed locally in that venv. The renderer runs in its own process with its
existing Torch 2.7 installation.

The model environment uses Torch 2.0.0, torchvision 0.15.1, mmcv-full 1.7.2 and
mmdet 2.28.2. Install the mmcv-full wheel matching CUDA 11.7 and Torch 2.0.0 from
<https://download.openmmlab.com/mmcv/dist/cu117/torch2.0.0/index.html>.

## Run in Ubuntu / WSL

```bash
BRIDGE_PY=/home/wenggongyu/sparsedrive_bridge/venv/bin/python
BRIDGE_ROOT=/mnt/d/Git/SparseDrive/tools/closed_loop
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}

"$BRIDGE_PY" "$BRIDGE_ROOT/verify.py" --attention --collision --navigation

"$BRIDGE_PY" "$BRIDGE_ROOT/run.py" \
  --steps 12 --warmup-steps 4 --initial-lateral 0.3 --command straight \
  --lidar-forward 0.985793 --start-index 0 \
  --output /mnt/c/Users/81844/Documents/Codex/2026-12-12/ni-h/outputs/reference_closed_loop/manual \
  --scratch /mnt/c/Users/81844/Documents/Codex/2026-12-12/ni-h/work/reference_manual
```

Output files include an MP4, per-step images, `rollout.json` and `summary.json`.
The video is encoded at the simulation rate of 2 FPS. Wall-clock inference and
rendering times are recorded separately. `--steps` must fit inside the scene's
reconstructed time span.

Four historical observations warm up the recurrent model before executing ego
actions. They follow recorded poses and span the first two seconds of this clip.
The six-second closed-loop run starts after that prelude. Initial velocity is
estimated from the preceding recorded poses. `--warmup-steps 0` enables a cold
start and includes first-call CUDA initialization in the first inference time.

## Interface and geometry

- Camera order is FRONT, FRONT_RIGHT, FRONT_LEFT. The front camera supplies the
  ego feature encoder's first-camera feature.
- The public model's camera-embedding layers share parameters across cameras.
  The bridge sets their runtime camera count to three and strictly loads all
  checkpoint parameters. Missing cameras are not synthesized or duplicated.
- A virtual LiDAR uses x right, y forward, z up, at 1.84023 m in the Waymo ego
  frame. Waymo ego uses x forward, y left, z up.
- Each 704 x 256 image uses a calibrated width resize and bottom crop.
  The intrinsics and projection matrix use the same image transform.
  The rasterizer's FoV is recomputed from the cropped image dimensions and
  focal lengths, so Gaussian covariance and point projection stay consistent.
- `T_global`, its inverse, and timestamps describe simulated ego motion.
  SparseDrive temporal state persists through the rollout.
- SparseDrive's released learned detection, map, motion and planning anchors
  are recovered from the checkpoint. Training data and K-means are unnecessary
  for initializing this inference model.
- The model uses PyTorch SDPA when flash-attn is unavailable and the repository's
  `grid_sample` aggregation implementation with strict normalized image-boundary
  masking, matching the native CUDA operator. The builder also applies the
  released config's FP16 inference wrapper. Compiled custom aggregation is
  unnecessary for this configuration.
- Render cameras move with simulated ego, while each camera's actor reference
  ego remains at the recorded pose. Therefore viewpoint changes do not move
  world-space vehicles.
- Navigation is a fixed, explicitly selected command. Future ground-truth
  trajectories are not used as the policy's input or its executed action.

## Scope of the experiment

This is a technical feasibility demo using nuScenes weights on a Waymo scene
with three front cameras. It does not establish Waymo driving performance or
the nuScenes benchmark scores. Other traffic follows recorded tracks and does
not react to the simulated ego. Collision rate, drivable-area compliance and
route completion require separate environment evaluation. Moving far outside
the reconstructed viewpoints can degrade rendered images.

On this machine, both the cold-start rollout and the four-frame warm-up rollout
completed 12 execution steps (six simulated seconds). Both slowed down and
departed rightward from the recorded route, ending approximately 64 m away from
the logged ego position. Late rendered views degraded substantially. The warm
rollout averaged about 0.171 s for model inference and 0.165 s for rendering and
packet generation (including an additional reference front view). It therefore
demonstrates technical integration, while stable driving remains unresolved.

The two rollouts start at different clip times. Their results alone do not
isolate the effect of warm-up, missing cameras, domain shift or the controller.

## Rightward drift investigation and repairs (2026-12-13)

Controlled replays used 18 recorded ego poses with either original Waymo images
or corresponding reconstructed views. Both inputs produced persistent small
rightward plans and underestimated velocity, before executing any controller.
For example, at frame index 20 the original-image plan ended at roughly
`[0.81, 17.74]` m in the LiDAR plane after three seconds, versus the logged
future position `[0.11, 49.87]` m. The predicted forward speed was 5.81 m/s,
while recorded motion was about 16.48 m/s. This does not isolate which parts of
the camera/data distribution difference cause the model's prediction error.

Three implementation repairs were made.

1. Recompute rasterization FoV after resizing and cropping. The original
   bridge retained uncropped FoV with cropped intrinsics. Across four matching
   frames, mean per-frame PSNR against original images improved from 29.88 dB
   to 31.30 dB.
2. Replace the fixed second-waypoint target and held steering with a
   speed-dependent lookahead and substep updates. A high-speed short-waypoint
   regression improved cross-track error from 0.448 m to 0.050 m.
3. Correct the upstream collision-rescoring center-offset indexing. It now
   changes each box's x/y center instead of modifying all fields of the first
   two boxes. In the recorded-pose diagnostic replays, rescoring did not change
   the selected trajectory, so this bug was not established as the main cause.

With the same warm-up, start pose, 0.3 m lateral perturbation and six-second
duration, the default repairs reduced final rightward lateral deviation from
23.20 m to 11.87 m (both measured in the logged vehicle frame). Total same-time position error changed from 64.22 m to
58.46 m. The larger part of the total error comes from longitudinal lag after
slowing down. Stable driving remains unresolved.

An additional diagnostic replaced the cached predicted forward speed with
simulator speed. It ended about 7.00 m right of the log and 54.56 m away in total.
That changes the model's state source and is not enabled by default. It is
labelled as an ablation in the report and its separate diagnostic script.

Run `verify.py --collision --attention` for controller, coordinate, collision
offset and attention checks. `verify.py --render` additionally checks moving
viewpoints, rigid-rig projection and actor world-position invariance.

Without trained SparseDrive weights, a 3DGS checkpoint can provide observations
but cannot provide a learned driving policy. A geometric controller can test the
rendering loop independently, and should be labelled separately from a model
closed-loop rollout.

## Six-camera nuScenes inference diagnostic (2026-12-13)

The public checkpoint was evaluated on the 81 keyframes from official mini-val
scenes 0103 and 0916. An untouched source snapshot used the original CUDA
aggregation, FlashAttention and test pipeline, in the same Torch 2.0 runtime.
Independent bridge preprocessing matched image tensors and projection matrices
exactly. This is an inference diagnostic, not the complete paper benchmark or
an exact recreation of the documented Torch 1.13 environment.

Native aggregation rejects normalized u/v <= 0 or >= 1. The original grid_sample
fallback could retain partial edge features there. The fallback now masks these
samples and sets align_corners=False explicitly. A 162-case comparison against
the real CUDA extension passed with maximum absolute error 2.09e-7. Run it with:

```bash
"$BRIDGE_PY" "$BRIDGE_ROOT/verify.py" --collision --attention \
  --aggregation-extension /home/wenggongyu/sparsedrive_bridge/baseline/upstream/projects/mmdet3d_plugin/ops/deformable_aggregation_ext.cpython-310-x86_64-linux-gnu.so
```

On 61 warmed frames with complete futures, native and repaired bridge 3-second
L2 were 2.646 and 2.669 m; their pose-derived speed MAE on 73 warmed frames was
0.216 m/s for both. Their average selected-plan difference over all 81 x 6 points
was 0.040 m, with a 2.411 m maximum. An unchanged native repeat also had a 2.437 m
maximum difference: nearly tied mode scores can amplify numerical differences,
and native CUDA accumulation uses atomicAdd. Do not claim bitwise equivalence.
Comparing old and corrected collision rescoring within one forward changed no
selected modes in these 81 frames.

Crucially, untouched model sources and native operators on the target Waymo
original images still predict 5.821 m/s at frame 20, versus recorded 16.476 m/s;
the 3-second endpoint is [0.820, 17.611] versus recorded [0.113, 49.869] m.
This excludes substitute operators as a sufficient explanation of target-scene
bias. All versions share the Waymo input adapter, so common calibration or
virtual-LiDAR errors remain to be separated from domain and speed differences.

The latest same-start six-second rollout still ends 11.631 m right of the log,
57.906 m behind, 59.063 m away in total. The new boundary and precision repairs
do not establish stable driving. Model and 3DGS weights were not retrained, and
the renderer and policy remain in separate processes/environments.

## Waymo input and domain audit (2026-12-13)

An additional 477 frame-inferences tested raw Waymo inputs, lens rectification,
one/three/five real cameras, reference frames and faster nuScenes mini scenes.
Independent raw-file geometry agreed with cached inputs to 0.000164 pixels on
visible synthetic check points. No axis-order or timestamp-unit error was found.

The original-image diagnostic branch now uses PIL BICUBIC, matching the official
RGB resize. Previous cached diagnostic packets used BILINEAR; their metrics stay
as historical results. The rendered path generates its target resolution directly.
The log-replay diagnostic also now labels the future LiDAR origin, matching the
official converter, rather than the future ego origin.

The largest measured input sensitivity was the virtual LiDAR's forward origin.
Its default offset is zero; one inspected nuScenes calibration has 0.985793 m
forward translation. A diagnostic using that translation, with both projections
and temporal poses transformed consistently, reduced Waymo speed MAE from 9.780
to 6.005 m/s and 3-second lateral MAE from 0.655 to 0.291 m on the same log.
Adding the two real side cameras reduced those errors to 4.746 m/s and 0.146 m.
Speed metrics use 14 warmed frames; future metrics use 11 complete futures.
Copying the full nuScenes rotation instead worsened lateral error. These are
source-calibration ablations, not a measured Waymo sensor installation or proof
of a universal optimal reference frame. The default closed-loop frame has not
been changed on the strength of this log alone.

Before using another sensor origin in a rollout, the controller must consistently
convert a planned sensor-point trajectory to its vehicle control reference. The
current renderer also reconstructs only three cameras, while the five-camera
experiment used actual recorded images. These results do not establish a new
five-camera closed loop or stable driving.

Faster nuScenes mini_train scenes 0796/1077 reached about 15.16 m/s; six-camera
speed MAE was 0.253 m/s, versus 0.305 with three and 0.311 with narrower intrinsics.
These may be training-seen scenes and are only an input-distribution diagnostic.
Neither a low speed ceiling nor narrower intrinsics alone explain all the
remaining Waymo error.

Stored Waymo point-to-pixel correspondences also had residuals not removed by
lens distortion. The bundled simple_waymo_open_dataset_reader comments out
per-point motion compensation. This is a conversion-path gap to check against
raw scan poses; it does not prove the provenance of every existing NPZ point or
directly explain the original-image policy bias, which does not consume LiDAR.

## Implemented reference conversion and navigation audit (2026-12-13)

`--lidar-forward` sets the virtual sensor origin ahead of the vehicle control
reference; it defaults to zero for the baseline. The current-scene experiment
uses 0.985793 m from an inspected nuScenes calibration, without claiming this is
a measured Waymo sensor installation or a universal optimal choice.

Both projection matrices and temporal world poses use that explicit transform.
The worker includes it in every packet; the rollout verifies consistency and
checks that changing only this reference does not change fixed-view pixels.
Actual observer camera calibration remains Waymo's calibration.

`sensor_trajectory_to_ego` accounts for the rotating sensor lever arm. For a
forward offset a and a planar no-slip vehicle, q_dot dot n(theta) = a*theta_dot.
Because this checkpoint predicts positions rather than future headings, cubic
Hermite interpolation and RK4 recover heading from the current orientation,
then remove the rotating lever arm. This assumes forward planar motion and
canonical upright virtual LiDAR axes. It does not infer arbitrary 3D attitude,
and ideal-circle regression accuracy is not an error bound on model predictions.
With supplied headings, the utility can use them directly.

The controller receives the converted vehicle path; it also computes desired
speed from vehicle displacement, so a sensor's forward offset does not add a
spurious offset/0.5 to velocity. A zero-offset path retains the original control
coordinates. Curved/stationary test cases passed with maximum inferred-reference
position error 1.06 mm. Existing geometry, collision, attention and native
aggregation parity checks also passed.

Eight rollouts (two 2-second checks, three paired 6-second starts) used the same
checkpoint, three cameras, four warm-up frames and 0.3 m lateral perturbation.
At actual policy starts 20/30/40, baseline -> adapted 6-second rightward errors
were 11.02->4.02, 12.25->4.18 and 12.75->4.94 m. Longitudinal lag remained around
41-42 m with adaptation, so this does not establish stable driving. The source
model and renderer environments/processes remain separate and no weights were
trained. `run_rollout` can reuse one model and renderer, resetting policy history
between cases; `--start-index` chooses the first historical frame.

Navigation order is centralized in `navigation.py`: right=[1,0,0] (branch 0),
left=[0,1,0] (branch 1), straight=[0,0,1] (branch 2). The actual decoder's three
branches were tested independently. All 80 executed frames in these rollouts
recorded straight, [0,0,1], branch 2, and exactly matched a candidate from that
branch. The released anchors' mean lateral endpoints are +4.204/-4.015/+0.097 m,
also consistent with right/left/straight. All 30 complete recorded-route checks
using the official +/-2 m threshold called for straight. A straight branch can
still predict a curved path; this fixed command is not a complete route planner.

The six-camera-trained checkpoint can consume the adapted three-camera runtime
because camera embedding parameters are shared, but this does not preserve
six-camera perception or planning quality. The renderer uses real FRONT,
FRONT_RIGHT and FRONT_LEFT views; it does not duplicate or pad missing views.
Previous six/three and five/three original-image ablations measured a camera
coverage effect. The current three-view reconstruction has not been validated
as a five/six-camera closed-loop scene.

## Simple reactive follower demo

`traffic_demo.py` adds one state-based reactive vehicle without changing the
learned Gaussian assets or SparseDrive weights. The existing reconstructed SUV
(track 6, 17,724 Gaussians) is deliberately initialized 30 m behind ego on the
approximate road path. This is a staged encounter, not a natural-log interaction.
The other reconstructed actors continue to replay the original tracks.

```bash
env LD_LIBRARY_PATH=/usr/lib/wsl/lib /home/wenggongyu/sparsedrive_bridge/venv/bin/python \
  /mnt/d/Git/SparseDrive/tools/closed_loop/traffic_demo.py \
  --track-id 6 --start-index 40 --steps 12 \
  --output /mnt/c/Users/81844/Documents/Codex/2026-12-12/ni-h/outputs/reactive_traffic/reproduce \
  --scratch /mnt/c/Users/81844/Documents/Codex/2026-12-12/ni-h/work/traffic_reproduce
```

The default runs three six-second cases: scripted ego cruise, scripted ego
brake/release, and SparseDrive driving ego. `--without-model` runs only the two
scripted traffic/rendering validations; it must not be described as learned ego
driving. `verify.py --traffic` runs the deterministic rule and reference checks.

`traffic.py` supplies a logged-centerline path, vehicle state, oriented-box
checks and a simple acceleration rule. A nearby aligned leader or short TTC
causes bounded braking; a clear gap permits acceleration toward target speed.
This is not IDM. Physics updates use shared pre-update states in steps no longer
than 50 ms. The ego controller's optional substep trace allows the traffic car
to react to ego movement inside each 0.5-second planning interval.

The worker accepts `actor_overrides` with track_id, a rigid world_pose and optional
velocity_world. Runtime ActorPose hooks convert the requested world pose into
each camera's recorded ego frame, with camera timestamp compensation. The scene
graph's actual Gaussian transforms are extracted and checked against the request.
An override is local to one request; omitting it restores original actor replay.
`actor_catalog()` exposes reconstructed assets and logged poses, and source frame
IDs are distinct from the clip-local frame IDs. Observer-only camera rendering
is available without changing SparseDrive's three-camera input.

Validated in the staged case: cruise kept follower speed at 16.64 m/s;
ego brake/release caused 16.64 -> 11.06 -> 12.92 m/s. The maximum follower speed
difference between these otherwise matched cases was 5.58 m/s. With SparseDrive
driving ego, follower speed reached 8.34 m/s and then recovered to 9.69 m/s as
ego left its following corridor and the leader changed. No NPC/ego or NPC/other
oriented-box overlap was detected at the 124 synchronous physics samples in
each of these three cases. These checks are not full physical collision or
driving-quality certification.

Videos show the ego front view, a following observer, and a BEV state plot. The
green ego wireframe is a display overlay, not an ego Gaussian mesh and not a
policy input. The reactive car is actual reconstructed Gaussian geometry. It is
behind ego in this encounter, so three front cameras do not establish two-way
visual negotiation or rear perception. Background reconstruction artifacts may
remain after moving the actor; the override image check exposes the original,
excluded and relocated views. Ego's previous rightward drift remains unresolved.

IDM can later replace the rule's acceleration law using the same interfaces. It
needs current/target speed, leader bumper gap and relative speed, vehicle sizes,
desired time headway/minimum gap, and acceleration/braking parameters. The demo
already provides these values from simulated states and an approximate path;
an HD map or new model training is unnecessary for this fixed-path prototype.
Intersections, lane changes and multiple reactive agents need more route and
leader-selection logic.

## Scripted SUV cut-in comparison

`scenario.py` and `suv_cases/*.json` define a time-parameterized reconstructed
SUV, while `suv_demo.py` injects it into Street Gaussians through
`actor_overrides` and runs SparseDrive in closed loop. `suv_view.py` is an
offline visualization script that pairs each action case with its baseline
and renders the comparison below. The SUV follows a scripted event timeline;
it is not a reactive NPC. The separate reactive follower demo is documented
above in `traffic_demo.py`.

![SparseDrive closed-loop comparison under scripted SUV cut-in](figures/suv_cutin_policy_compare.png)

At `t = 2.50 s`, both panels share the same initial SUV speed of 16.48 m/s and
the same reported road offset. In `side_cruise`, the SUV remains in the
adjacent lane and is labeled `cruise`. In `cutin`, a quintic smootherstep lane
change moves the SUV toward the ego lane, so its mode is `lane_change`. With
the same navigation command, the learned planner reduces ego speed from
9.30 m/s to 8.81 m/s and lowers the first-step target speed from 9.19 m/s to
8.54 m/s. Blue and red curves show ego and SUV histories in the current ego
frame; green dots are the six predicted ego waypoints. `First step` denotes the
average speed implied by the first 0.5 s waypoint, not an instantaneous speed.
