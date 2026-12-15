"""Run public SparseDrive Stage 2 weights against a reconstructed Waymo scene."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from geometry import (advance_ego, trajectory_to_world, make_ego_from_lidar,
                      sensor_trajectory_to_ego)
from navigation import COMMANDS, encode_command


class GaussianWorker:
    def __init__(self, args, scratch):
        self.log = (scratch / "renderer.log").open("w")
        command = [args.sg_python, "-u", str(Path(__file__).with_name("sg_worker.py")),
                   "--sg-root", args.sg_root, "--config", args.sg_config,
                   "--packet-dir", str(scratch / "packets"),
                   "--lidar-forward", str(getattr(args, "lidar_forward", 0.0))]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, text=True, bufsize=1)
        self.info = self.receive()

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Street Gaussians worker exited. Check renderer.log.")
        return json.loads(line)

    def actor_catalog(self):
        self.process.stdin.write('{"op":"actor_catalog"}\n')
        self.process.stdin.flush()
        return self.receive()

    def render(self, index, pose, tag, reference=False, include_original=False, lidar_forward=None,
               actor_overrides=None, camera_ids=None, exclude_actor_ids=None, full_front=False):
        request = {"index": index, "ego_pose": pose.tolist(), "tag": tag,
                   "reference": reference, "include_original": include_original}
        if full_front:
            request["full_front"] = True
        if lidar_forward is not None:
            request["lidar_forward"] = float(lidar_forward)
        if actor_overrides is not None:
            request["actor_overrides"] = actor_overrides
        if camera_ids is not None:
            request["camera_ids"] = list(camera_ids)
        if exclude_actor_ids is not None:
            request["exclude_actor_ids"] = list(exclude_actor_ids)
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        message = self.receive()
        with np.load(message["packet"]) as data:
            packet = {key: data[key] for key in data.files}
        return packet, message["render_seconds"]

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"op":"stop"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=15)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.terminate()
                self.process.wait(timeout=10)
        self.log.close()


def build_policy(args, scratch):
    from mmcv import Config
    from mmcv.runner import wrap_fp16_model
    from mmdet.models import build_detector

    root = Path(args.sparsedrive_root).resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    import projects.mmdet3d_plugin  # Registers model components.

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    config = Config.fromfile(str(root / "projects/configs/sparsedrive_small_stage2.py"))
    model_config = config.model
    model_config.img_backbone.pretrained = None
    model_config.use_deformable_func = False
    num_cams = getattr(args, "num_cams", 3)
    # These learned anchors are included in the released checkpoint.
    for head_name in ["det_head", "map_head"]:
        head_config = model_config.head[head_name]
        anchor_key = f"head.{head_name}.instance_bank.anchor"
        head_config.instance_bank.anchor = state[anchor_key].numpy()
        head_config.deformable_model.num_cams = num_cams
        head_config.deformable_model.use_deformable_func = False
    motion = model_config.head.motion_plan_head
    for name in ["motion_anchor", "plan_anchor"]:
        anchor_path = scratch / f"{name}.npy"
        np.save(anchor_path, state[f"head.motion_plan_head.{name}"].numpy())
        motion[name] = str(anchor_path)
    model = build_detector(model_config).cuda().eval()
    # Use the released config's inference precision, as in tools/test.py.
    if config.get("fp16") is not None:
        wrap_fp16_model(model)
    # Strict loading detects any accidental architecture or checkpoint mismatch.
    model.load_state_dict(state, strict=True)
    print(json.dumps({"policy_loaded": True, "state_tensors": len(state),
                      "attention": "PyTorch SDPA", "aggregation": "PyTorch grid_sample",
                      "fp16_enabled": config.get("fp16") is not None,
                      "camera_count": num_cams}), flush=True)
    del checkpoint, state
    return model


def infer(model, packet, command):
    rgb = torch.from_numpy(packet["images"].copy()).cuda().float().permute(0, 3, 1, 2)
    mean = rgb.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = rgb.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    image = ((rgb - mean) / std)[None]
    pose = packet["world_from_lidar"]
    timestamp = float(packet["timestamp"])
    one_hot = encode_command(command)
    cmd = int(one_hot.argmax())
    command_tensor = torch.from_numpy(one_hot)[None].cuda()
    with torch.no_grad():
        output = model(
            image, timestamp=torch.tensor([timestamp], dtype=torch.float64, device="cuda"),
            projection_mat=torch.from_numpy(packet["projection_mat"])[None].cuda(),
            image_wh=torch.tensor([[[704, 256]] * len(rgb)], dtype=torch.float32, device="cuda"),
            gt_ego_fut_cmd=command_tensor,
            img_metas=[{"T_global": pose, "T_global_inv": np.linalg.inv(pose), "timestamp": timestamp}],
        )[0]["img_bbox"]
    final_plan = output["final_planning"].numpy()
    candidates = output["planning"].numpy()[cmd]
    candidate_errors = np.abs(candidates - final_plan[None]).max(axis=(1, 2))
    selected_mode = int(candidate_errors.argmin())
    if candidate_errors[selected_mode] > 1e-5:
        raise RuntimeError("Decoded plan did not match the requested navigation branch.")
    output["navigation_audit"] = dict(command=command, one_hot=one_hot.tolist(),
                                      branch_index=cmd, selected_mode=selected_mode,
                                      selected_branch_max_abs_error=float(candidate_errors[selected_mode]))
    return final_plan, output


def make_frame(packet, log_path, ego_path, plan_world, step, elapsed, speed, command="straight"):
    strip = np.concatenate([packet["images"][2], packet["images"][0], packet["images"][1]], axis=1)
    strip = cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)
    canvas = np.full((720, 1408, 3), 24, np.uint8)
    canvas[:256] = cv2.resize(strip, (1408, 256))
    chart = canvas[280:690, 30:780]
    paths = [np.asarray(log_path)[:, :2], np.asarray(ego_path)[:, :2], plan_world[:, :2]]
    points = np.concatenate(paths)
    low, high = points.min(axis=0) - 5, points.max(axis=0) + 5
    scale = min((chart.shape[1] - 50) / (high[0] - low[0]), (chart.shape[0] - 50) / (high[1] - low[1]))

    def pixels(path):
        xy = (path - low) * scale + 25
        xy[:, 1] = chart.shape[0] - xy[:, 1]
        return np.int32(xy)

    for path, color in zip(paths, [(150, 150, 150), (80, 220, 90), (250, 190, 70)]):
        cv2.polylines(chart, [pixels(path)], False, color, 3, cv2.LINE_AA)
    cv2.circle(chart, tuple(pixels(paths[1])[-1]), 6, (80, 220, 90), -1)
    for i, (text, color) in enumerate([
        (f"SparseDrive + Street Gaussians | step {step}", (240, 240, 240)),
        (f"Simulation time  {elapsed:.2f} s", (220, 220, 220)),
        (f"Ego speed  {speed:.2f} m/s", (220, 220, 220)),
        ("Green  simulated ego", (80, 220, 90)),
        ("Blue   converted vehicle plan", (250, 190, 70)),
        ("Gray   recorded ego", (150, 150, 150)),
        ("Public nuScenes weights / 3 Waymo cameras", (180, 190, 255)),
        (f"Command: {command} | traffic replays log", (180, 190, 255)),
    ]):
        cv2.putText(canvas, text, (810, 315 + 43 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, color, 1, cv2.LINE_AA)
    return canvas


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparsedrive-root", default="/mnt/d/Git/SparseDrive")
    parser.add_argument("--checkpoint", default="/home/wenggongyu/sparsedrive_bridge/ckpt/sparsedrive_stage2.pth")
    parser.add_argument("--sg-root", default="/home/wenggongyu/sg_run")
    parser.add_argument("--sg-python", default="/home/wenggongyu/miniconda3/envs/sg/bin/python")
    parser.add_argument("--sg-config", default="configs/example/waymo_train_002_12gb.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--initial-lateral", type=float, default=0.3)
    parser.add_argument("--start-index", type=int, default=0, help="First historical frame, before warm-up")
    parser.add_argument("--lidar-forward", type=float, default=0.0,
                        help="Virtual LiDAR origin ahead of vehicle control reference, in meters")
    parser.add_argument("--command", choices=COMMANDS, default="straight")
    return parser


def run_rollout(args, model=None, worker=None):
    output, scratch = Path(args.output).resolve(), Path(args.scratch).resolve()
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    if args.steps < 1:
        raise ValueError("steps must be positive")
    if args.warmup_steps < 0:
        raise ValueError("warmup-steps must be nonnegative")
    ego_from_lidar = make_ego_from_lidar(args.lidar_forward)
    torch.set_num_threads(4)
    if model is None:
        model = build_policy(args, scratch)
    model.head.det_head.instance_bank.reset()
    model.head.map_head.instance_bank.reset()
    model.head.motion_plan_head.instance_queue.reset()
    torch.cuda.reset_peak_memory_stats()
    owns_worker = worker is None
    if owns_worker:
        worker = GaussianWorker(args, scratch)
    def render(index, pose, tag, **kwargs):
        packet, seconds = worker.render(index, pose, output.name + "_" + tag,
                                         lidar_forward=args.lidar_forward, **kwargs)
        np.testing.assert_allclose(packet["world_from_lidar"], pose @ ego_from_lidar, atol=1e-5)
        np.testing.assert_allclose(packet["ego_from_lidar"], ego_from_lidar, atol=1e-10)
        return packet, seconds
    writer = None
    records = []
    try:
        poses = np.asarray(worker.info["log_ego_poses"])
        times = np.asarray(worker.info["timestamps"])
        if args.start_index < 0 or args.start_index >= len(poses):
            raise ValueError("start-index is outside the scene.")
        timeline = [args.start_index]
        for _ in range(args.warmup_steps + args.steps):
            next_index = int(np.argmin(abs(times - times[timeline[-1]] - 0.5)))
            if next_index <= timeline[-1]:
                raise ValueError("Requested rollout exceeds the reconstructed time range.")
            timeline.append(next_index)
        history, selected = timeline[:args.warmup_steps], timeline[args.warmup_steps:]
        warmup = []
        for index in history:
            packet, _ = render(index, poses[index], f"warmup_{index:03d}")
            started = time.perf_counter()
            infer(model, packet, args.command)
            torch.cuda.synchronize()
            warmup.append({"frame_index": index, "inference_seconds": time.perf_counter() - started})
            print(json.dumps({"warmup_frame": index, "inference_seconds": warmup[-1]["inference_seconds"]}), flush=True)
        start_index = selected[0]
        start_time = times[start_index]
        pose = poses[start_index].copy()
        pose[:3, 3] += pose[:3, 1] * args.initial_lateral
        speed_indices = [history[-1], start_index] if history else selected[:2]
        speed = float(np.linalg.norm(poses[speed_indices[1], :2, 3] - poses[speed_indices[0], :2, 3]) /
                      (times[speed_indices[1]] - times[speed_indices[0]]))
        ego_path = [pose[:3, 3].copy()]
        log_path = poses[selected, :3, 3]

        # Same-time view perturbation proves that actor world transforms are decoupled.
        base, _ = render(start_index, poses[start_index], "invariant_base")
        shifted, _ = render(start_index, pose, "invariant_shift")
        actor_delta = float(np.max(np.abs(base["actor_positions"] - shifted["actor_positions"]))) if len(base["actor_positions"]) else 0.0
        pixel_delta = float(np.abs(base["images"].astype(float) - shifted["images"].astype(float)).mean())
        if actor_delta > 1e-5:
            raise RuntimeError("Changing ego viewpoint moved world-space actors.")
        if args.initial_lateral != 0 and pixel_delta <= 0:
            raise RuntimeError("Moving the camera did not change rendered observations.")
        reference_image_delta = 0
        if args.lidar_forward != 0:
            zero_reference, _ = worker.render(start_index, poses[start_index], output.name + "_zero_reference", lidar_forward=0.0)
            reference_image_delta = int(np.abs(base["images"].astype(int)-zero_reference["images"].astype(int)).max())
            if reference_image_delta != 0:
                raise RuntimeError("Changing only the virtual sensor reference changed rendered pixels.")
            expected_projection = zero_reference["projection_mat"] @ np.linalg.inv(make_ego_from_lidar()) @ ego_from_lidar
            np.testing.assert_allclose(base["projection_mat"], expected_projection, rtol=2e-6, atol=1e-3)

        import imageio.v2 as imageio
        writer = imageio.get_writer(str(output / "ego_closed_loop.mp4"), fps=2, codec="libx264", quality=8)
        for step, index in enumerate(selected[:-1]):
            started = time.perf_counter()
            packet, render_seconds = render(index, pose, f"step_{step:03d}", reference=True)
            inference_start = time.perf_counter()
            trajectory, result = infer(model, packet, args.command)
            torch.cuda.synchronize()
            inference_seconds = time.perf_counter() - inference_start
            world_plan = trajectory_to_world(trajectory, packet["world_from_lidar"])
            control_plan, future_yaw = sensor_trajectory_to_ego(trajectory, ego_from_lidar, return_yaw=True)
            vehicle_points = np.column_stack([control_plan, np.zeros(len(control_plan)), np.ones(len(control_plan))])
            control_world = (vehicle_points @ pose.T)[:, :3]
            frame = make_frame(packet, log_path, ego_path, control_world, step,
                               times[index] - start_time, speed, args.command)
            imageio.imwrite(str(output / f"step_{step:03d}.jpg"), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            dt = float(times[selected[step + 1]] - times[index])
            next_pose, next_speed, control = advance_ego(pose, speed, trajectory, dt,
                                                        ego_from_lidar=ego_from_lidar)
            record = {"step": step, "frame_index": int(index), "time_s": float(times[index] - start_time),
                      "ego_pose": pose.tolist(), "next_ego_pose": next_pose.tolist(),
                      "log_ego_pose": poses[index].tolist(), "speed_mps": speed,
                      "trajectory_lidar": trajectory.tolist(), "trajectory_world": world_plan.tolist(),
                      "control_trajectory_ego": control_plan.tolist(), "control_trajectory_world": control_world.tolist(),
                      "estimated_future_ego_yaw_rad": future_yaw.tolist(),
                      "ego_from_lidar": ego_from_lidar.tolist(), "navigation": result["navigation_audit"],
                      "camera_ids": packet["camera_ids"].tolist(),
                      "render_seconds": render_seconds, "inference_seconds": inference_seconds,
                      "wall_seconds": time.perf_counter() - started,
                      "deviation_from_log_m": float(np.linalg.norm(pose[:2, 3] - poses[index, :2, 3])),
                      "view_difference_mae_255": float(np.abs(packet["images"][0].astype(float) - packet["reference_front"].astype(float)).mean()),
                      "control": control}
            predicted_status = model.head.motion_plan_head.instance_queue.prev_ego_status[0, 0]
            record["predicted_ego_status"] = predicted_status.detach().cpu().tolist()
            record["predicted_forward_speed_mps"] = float(predicted_status[6])
            records.append(record)
            (output / "rollout.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
            print(json.dumps({key: record[key] for key in ["step", "time_s", "speed_mps", "deviation_from_log_m", "inference_seconds", "render_seconds"]}), flush=True)
            pose, speed = next_pose, next_speed
            ego_path.append(pose[:3, 3].copy())

        final_log_pose = poses[selected[-1]]
        final_log_error = final_log_pose[:3, :3].T @ (pose[:3, 3] - final_log_pose[:3, 3])
        yaw_difference = np.arctan2(pose[1, 0], pose[0, 0]) - np.arctan2(final_log_pose[1, 0], final_log_pose[0, 0])
        summary = {"completed_steps": len(records), "simulation_seconds": float(times[selected[-1]] - start_time),
                   "checkpoint": args.checkpoint, "sg_iteration": worker.info["iteration"],
                   "strict_checkpoint_load_passed": True, "torch_version": torch.__version__,
                   "torch_cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                   "model_peak_allocated_vram_mb": torch.cuda.max_memory_allocated() / 1024 ** 2,
                   "camera_count": 3, "command": args.command, "initial_lateral_m": args.initial_lateral,
                   "command_one_hot": encode_command(args.command).tolist(),
                   "navigation_branch_checks_passed": all(r["navigation"]["selected_branch_max_abs_error"] <= 1e-5 for r in records),
                   "lidar_forward_m": args.lidar_forward, "ego_from_lidar": ego_from_lidar.tolist(),
                   "control_reference": "vehicle origin; nonholonomic sensor lever-arm conversion",
                   "reference_origin_image_delta_max_255": reference_image_delta,
                   "warmup_steps": len(warmup), "warmup": warmup,
                   "source_start_frame_index": start_index,
                   "actor_world_position_change_m": actor_delta, "initial_view_difference_mae_255": pixel_delta,
                   "final_deviation_from_log_m": float(np.linalg.norm(pose[:2, 3] - poses[selected[-1], :2, 3])),
                   "final_log_frame_error_m": final_log_error.tolist(),
                   "final_heading_error_degrees": float(np.rad2deg(np.arctan2(np.sin(yaw_difference), np.cos(yaw_difference)))),
                   "distance_travelled_m": float(np.linalg.norm(np.diff(ego_path, axis=0), axis=1).sum()),
                   "mean_inference_seconds": float(np.mean([r["inference_seconds"] for r in records])),
                   "mean_render_seconds": float(np.mean([r["render_seconds"] for r in records])),
                   "limitations": ["nuScenes weights evaluated on Waymo with three front cameras",
                                   "traffic replays log tracks", "no collision or driving-quality pass asserted",
                                   "fixed straight navigation command"],
                   "executed_ego_positions": np.asarray(ego_path).tolist(),
                   "recorded_ego_positions": log_path.tolist()}
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        cv2.imwrite(str(output / "preview.jpg"), frame)
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        if writer is not None:
            writer.close()
        if owns_worker:
            worker.close()


def main():
    run_rollout(make_parser().parse_args())


if __name__ == "__main__":
    main()
