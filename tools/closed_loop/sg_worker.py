"""Persistent Street Gaussians renderer with a JSON-lines control channel.

Run this process with the existing Street Gaussians Python environment.
The camera moves with simulated ego. Actor reference ego stays on the log.
"""
import argparse
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from geometry import make_ego_from_lidar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sg-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--packet-dir", required=True)
    parser.add_argument("--lidar-forward", type=float, default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path(args.sg_root).resolve()
    packet_dir = Path(args.packet_dir).resolve()
    packet_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    os.environ["PWD"] = str(root)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    sys.path.insert(0, str(root))
    sys.argv = [sys.argv[0], "--config", args.config, "mode", "evaluate"]

    with contextlib.redirect_stdout(sys.stderr), torch.no_grad():
        from lib.datasets.dataset import Dataset
        from lib.config import cfg
        from lib.models.street_gaussian_model import StreetGaussianModel
        from lib.models.street_gaussian_renderer import StreetGaussianRenderer
        from lib.utils.camera_utils import Camera

        dataset = Dataset()
        scene_metadata = dataset.scene_info.metadata
        cameras = dataset.train_cameras[1] + dataset.test_cameras[1]
        by_frame = {}
        for camera in cameras:
            by_frame.setdefault(camera.meta["frame_idx"], {})[camera.meta["cam"]] = camera
            # The online renderer needs calibration, not stored training pixels.
            camera.original_image = torch.empty(0)
            camera.guidance.clear()
        del dataset
        gc.collect()
        gaussians = StreetGaussianModel(scene_metadata)
        checkpoints = list(Path(cfg.trained_model_dir).glob("iteration_*.pth"))
        if not checkpoints:
            raise FileNotFoundError(cfg.trained_model_dir)
        checkpoint = max(checkpoints, key=lambda path: int(path.stem.split("_")[-1]))
        loaded_iteration = int(checkpoint.stem.split("_")[-1])
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        gaussians.load_state_dict(state_dict=state)
        del state
        gc.collect()
        renderer = StreetGaussianRenderer()
        frame_ids = sorted(by_frame)
        # Front first, matching the ego feature encoder's selection of camera 0.
        camera_ids = [0, 2, 1]
        if any(set(camera_ids) - set(by_frame[i]) for i in frame_ids):
            raise ValueError("The demo requires FRONT, FRONT_RIGHT and FRONT_LEFT.")
        poses = [by_frame[i][0].ego_pose.cpu().numpy() for i in frame_ids]
        timestamps = [float(by_frame[i][0].meta["timestamp"]) for i in frame_ids]

    # Virtual nuScenes-style LiDAR axes: x right, y forward, z up.
    default_ego_from_lidar = make_ego_from_lidar(args.lidar_forward)
    print(json.dumps({"ready": True, "iteration": loaded_iteration,
                      "frame_ids": frame_ids, "timestamps": timestamps,
                      "log_ego_poses": np.asarray(poses).tolist(),
                      "camera_ids": camera_ids, "ego_from_lidar": default_ego_from_lidar.tolist()}), flush=True)

    for line in sys.stdin:
        request = json.loads(line)
        if request.get("op") == "stop":
            break
        started = time.perf_counter()
        index = int(request["index"])
        if index < 0 or index >= len(frame_ids):
            raise ValueError("Requested time lies outside the reconstructed scene.")
        frame = frame_ids[index]
        simulated_pose = np.asarray(request["ego_pose"], dtype=np.float64)
        ego_from_lidar = make_ego_from_lidar(request.get("lidar_forward", args.lidar_forward))
        reference_pose = np.asarray(poses[index], dtype=np.float64)
        delta = simulated_pose @ np.linalg.inv(reference_pose)
        world_from_lidar = simulated_pose @ ego_from_lidar
        images, projection_mats, actor_positions = [], [], []
        reference_front = None
        original_images = []

        with contextlib.redirect_stdout(sys.stderr), torch.no_grad():
            for cam_id in camera_ids:
                template = by_frame[frame][cam_id]
                camera_from_world = np.linalg.inv(delta @ template.get_extrinsic())
                # Match SparseDrive's deterministic width resize and bottom crop.
                width, height = 704, 256
                resize = width / template.image_width
                resized_height = int(template.image_height * resize)
                crop_top = resized_height - height
                intrinsic = template.get_intrinsic().copy()
                intrinsic[:2] *= resize
                intrinsic[1, 2] -= crop_top
                if request.get("include_original", False):
                    from PIL import Image
                    original_path = Path(cfg.source_path) / "images" / f"{template.image_name}.png"
                    with Image.open(original_path) as original:
                        original_resize = width / original.width
                        original_height = int(original.height * original_resize)
                        # SparseDrive's official ResizeCropFlipImage uses PIL's
                        # RGB default (bicubic), including its antialiasing.
                        original = original.resize((width, original_height), Image.Resampling.BICUBIC)
                        original = original.crop((0, original_height - height, width, original_height))
                        original_images.append(np.asarray(original.convert("RGB")))
                metadata = template.meta.copy()
                # This log pose is required to reconstruct world-space actors.
                metadata["ego_pose"] = template.ego_pose.cpu().numpy().copy()
                metadata["extrinsic"] = template.extrinsic.cpu().numpy().copy()
                camera = Camera(
                    id=template.id, R=camera_from_world[:3, :3].T,
                    T=camera_from_world[:3, 3],
                    FoVx=2 * math.atan(width / (2 * intrinsic[0, 0])),
                    FoVy=2 * math.atan(height / (2 * intrinsic[1, 1])),
                    K=intrinsic, image=torch.zeros(3, height, width),
                    image_name=template.image_name, metadata=metadata, guidance={},
                )
                # Rasterization uses FoV for covariance and K for projection.
                # Both must describe this resized and cropped image.
                np.testing.assert_allclose(
                    [width / (2 * math.tan(camera.FoVx / 2)),
                     height / (2 * math.tan(camera.FoVy / 2))],
                    [intrinsic[0, 0], intrinsic[1, 1]], rtol=1e-6,
                )
                result = renderer.render(camera, gaussians)
                images.append((result["rgb"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
                intrinsic4 = np.eye(4)
                intrinsic4[:3, :3] = intrinsic
                projection_mats.append(intrinsic4 @ camera_from_world @ world_from_lidar)
                if cam_id == 0:
                    actor_positions = gaussians.obj_trans.cpu().numpy() if gaussians.graph_obj_list else np.empty((0, 3))
                    if request.get("reference", False):
                        camera.set_extrinsic(template.get_extrinsic())
                        ref = renderer.render(camera, gaussians)["rgb"]
                        reference_front = (ref.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            torch.cuda.synchronize()

        packet = packet_dir / f"packet_{request.get('tag', index)}.npz"
        arrays = dict(images=np.stack(images), projection_mat=np.float32(projection_mats),
                      world_from_lidar=world_from_lidar, actor_positions=actor_positions,
                      timestamp=np.float64(timestamps[index]), log_ego_pose=reference_pose,
                      ego_from_lidar=ego_from_lidar, camera_ids=np.asarray(camera_ids))
        if reference_front is not None:
            arrays["reference_front"] = reference_front
        if original_images:
            arrays["original_images"] = np.stack(original_images)
        temporary = packet.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.savez(file, **arrays)
        temporary.replace(packet)
        print(json.dumps({"packet": str(packet), "index": index,
                          "render_seconds": time.perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
