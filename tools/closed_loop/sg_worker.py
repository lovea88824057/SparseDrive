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
import types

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
        from lib.utils.general_utils import quaternion_to_matrix, matrix_to_quaternion

        # Rendering uses only calibration. Do not decode all training images
        # and masks into RAM just to discard them before the first request.
        from unittest.mock import patch
        def calibrated_cameras(infos, resolution_scale):
            cameras = []
            for info in infos:
                scale = min(1., 1600 / info.width) / resolution_scale
                K = info.K.copy()
                K[:2] *= scale
                c = Camera(id=info.uid, R=info.R, T=info.T, FoVx=info.FovX,
                           FoVy=info.FovY, K=K, image=torch.zeros(3, int(info.height*scale), int(info.width*scale)),
                           image_name=info.image_name, metadata=info.metadata.copy(), guidance={})
                c.original_image = torch.empty(0)
                cameras.append(c)
            return cameras
        with patch("lib.datasets.dataset.cameraList_from_camInfos", calibrated_cameras):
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
        torch.cuda.empty_cache()
        renderer = StreetGaussianRenderer()
        frame_ids = sorted(by_frame)
        # Front first, matching the ego feature encoder's selection of camera 0.
        camera_ids = [0, 2, 1]
        if any(set(camera_ids) - set(by_frame[i]) for i in frame_ids):
            raise ValueError("The demo requires FRONT, FRONT_RIGHT and FRONT_LEFT.")
        poses = [by_frame[i][0].ego_pose.cpu().numpy() for i in frame_ids]
        timestamps = [float(by_frame[i][0].meta["timestamp"]) for i in frame_ids]

    # Keep world-space overrides outside learned parameters and recorded tracks.
    # ActorPose expects poses in each camera's RECORDED ego frame, so convert
    # independently for all cameras; observer motion must not move the actor.
    object_models = {int(getattr(gaussians, name).track_id): getattr(gaussians, name)
                     for name in gaussians.obj_list}
    original_translation = gaussians.actor_pose.get_tracking_translation if object_models else None
    original_rotation = gaussians.actor_pose.get_tracking_rotation if object_models else None
    actor_overrides = {}
    actor_paint_counts = {}
    override_timestamp = 0.0

    # Change only transient SH features of neutral, bright body Gaussians.
    # Learned parameters stay untouched, and removing the request restores them.
    for track_id, object_model in object_models.items():
        original_features = object_model.get_features_fourier
        def painted_features(self, frame, _track=track_id, _original=original_features):
            features = _original(frame)
            appearance = actor_overrides.get(_track, {}).get('appearance')
            if not appearance:
                return features
            tint = features.new_tensor(appearance['body_tint_rgb'])
            strength = float(appearance.get('strength', .9))
            original_rgb = features[:,0] * .28209479177387814 + .5
            brightness = original_rgb.mean(-1)
            neutral = (original_rgb.amax(-1)-original_rgb.amin(-1)) < .3
            body = (brightness > .25) & neutral & (self.get_xyz[:,2] > -float(self.bbox[2])*.30)
            actor_paint_counts[_track] = int(body.sum())
            result = features.clone()
            color = (tint[None] * (.55+.65*brightness[:,None])).clamp(0,1)
            result[body,0] = ((1-strength)*original_rgb[body]+strength*color[body]-.5)/.28209479177387814
            result[body,1:] *= 1-.7*strength
            return result
        object_model.get_features_fourier = types.MethodType(painted_features, object_model)

    def override_world_pose(track_id, camera):
        override = actor_overrides[int(track_id)]
        pose = np.asarray(override["world_pose"], dtype=np.float64).copy()
        velocity = np.asarray(override.get("velocity_world", [0, 0, 0]), dtype=np.float64)
        pose[:3, 3] += velocity * (float(camera.meta["timestamp"])-override_timestamp)
        return pose

    def tracking_translation(self, track_id, camera):
        if int(track_id) not in actor_overrides:
            return original_translation(track_id, camera)
        world = override_world_pose(track_id, camera)
        recorded_ego = camera.ego_pose.detach().cpu().numpy().astype(np.float64)
        local = np.linalg.inv(recorded_ego) @ world
        return camera.ego_pose.new_tensor(local[:3, 3])

    def tracking_rotation(self, track_id, camera):
        if int(track_id) not in actor_overrides:
            return original_rotation(track_id, camera)
        world = override_world_pose(track_id, camera)
        recorded_ego = camera.ego_pose.detach().cpu().numpy().astype(np.float64)
        local = np.linalg.inv(recorded_ego) @ world
        return matrix_to_quaternion(camera.ego_pose.new_tensor(local[:3, :3]))

    if object_models:
        gaussians.actor_pose.get_tracking_translation = types.MethodType(tracking_translation, gaussians.actor_pose)
        gaussians.actor_pose.get_tracking_rotation = types.MethodType(tracking_rotation, gaussians.actor_pose)

    def world_actor_states(camera, use_overrides=True):
        values = []
        for track_id, model in object_models.items():
            if not model.start_frame <= camera.meta["frame"] <= model.end_frame:
                continue
            translation = (tracking_translation(None, track_id, camera) if use_overrides
                           else original_translation(track_id, camera))
            rotation = (tracking_rotation(None, track_id, camera) if use_overrides
                        else original_rotation(track_id, camera))
            local = np.eye(4)
            local[:3, :3] = quaternion_to_matrix(rotation.reshape(1,4))[0].detach().cpu().numpy()
            local[:3, 3] = translation.detach().cpu().numpy()
            world = camera.ego_pose.detach().cpu().numpy().astype(np.float64) @ local
            values.append(dict(track_id=track_id, world_pose=world.tolist()))
        return values

    # Virtual nuScenes-style LiDAR axes: x right, y forward, z up.
    default_ego_from_lidar = make_ego_from_lidar(args.lidar_forward)
    print(json.dumps({"ready": True, "iteration": loaded_iteration,
                      "frame_ids": frame_ids, "timestamps": timestamps,
                      "source_frame_ids": [int(by_frame[i][0].meta['frame']) for i in frame_ids],
                      "log_ego_poses": np.asarray(poses).tolist(),
                      "camera_ids": camera_ids, "ego_from_lidar": default_ego_from_lidar.tolist()}), flush=True)

    for line in sys.stdin:
        request = json.loads(line)
        if request.get("op") == "stop":
            break
        if request.get("op") == "actor_catalog":
            with torch.no_grad():
                tracks = [dict(index=i, timestamp=timestamps[i],
                               source_frame=int(by_frame[frame_ids[i]][0].meta['frame']),
                               actors=world_actor_states(by_frame[frame_ids[i]][0], use_overrides=False))
                          for i in range(len(frame_ids))]
            metadata = [dict(track_id=track_id, name=model.model_name, length=float(model.bbox[0]),
                             width=float(model.bbox[1]), height=float(model.bbox[2]),
                             start_frame=int(model.start_frame), end_frame=int(model.end_frame),
                             gaussian_count=int(model.get_xyz.shape[0]), category=model.obj_class)
                        for track_id, model in object_models.items()]
            print(json.dumps(dict(actors=metadata, tracks=tracks)), flush=True)
            continue
        started = time.perf_counter()
        index = int(request["index"])
        if index < 0 or index >= len(frame_ids):
            raise ValueError("Requested time lies outside the reconstructed scene.")
        frame = frame_ids[index]
        simulated_pose = np.asarray(request["ego_pose"], dtype=np.float64)
        ego_from_lidar = make_ego_from_lidar(request.get("lidar_forward", args.lidar_forward))
        reference_pose = np.asarray(poses[index], dtype=np.float64)
        actor_overrides = {int(value["track_id"]): value for value in request.get("actor_overrides", [])}
        actor_paint_counts = {}
        override_timestamp = timestamps[index]
        for track_id, value in actor_overrides.items():
            if track_id not in object_models:
                raise ValueError(f"No reconstructed actor {track_id}.")
            pose = np.asarray(value["world_pose"], dtype=np.float64)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError("Actor override must be a finite 4x4 world pose.")
            velocity = np.asarray(value.get('velocity_world', [0,0,0]), dtype=np.float64)
            if velocity.shape != (3,) or not np.isfinite(velocity).all():
                raise ValueError('Actor velocity must contain three finite world components.')
            if value.get('appearance'):
                appearance=value['appearance']
                tint=np.asarray(appearance['body_tint_rgb'],dtype=np.float64)
                strength=float(appearance.get('strength',.9))
                if tint.shape!=(3,) or not np.isfinite(tint).all() or np.any(tint<0) or np.any(tint>1):
                    raise ValueError('Body tint RGB must contain three values in [0,1].')
                if not np.isfinite(strength) or not 0<=strength<=1:
                    raise ValueError('Body tint strength must be in [0,1].')
            np.testing.assert_allclose(pose[3], [0,0,0,1], atol=1e-8)
            np.testing.assert_allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-4)
            np.testing.assert_allclose(np.linalg.det(pose[:3,:3]), 1., atol=1e-4)
            source_frame = int(by_frame[frame][0].meta['frame'])
            if not object_models[track_id].start_frame <= source_frame <= object_models[track_id].end_frame:
                raise ValueError(f"Actor {track_id} is outside its reconstructed time range.")
        delta = simulated_pose @ np.linalg.inv(reference_pose)
        world_from_lidar = simulated_pose @ ego_from_lidar
        images, projection_mats, actor_positions = [], [], []
        reference_front = None
        original_images = []

        selected_cameras = request.get("camera_ids", camera_ids)
        if not selected_cameras or any(cam_id not in camera_ids for cam_id in selected_cameras):
            raise ValueError("Requested camera is not part of the reconstructed rig.")
        excluded_ids = request.get("exclude_actor_ids", [])
        if any(int(track_id) not in object_models for track_id in excluded_ids):
            raise ValueError("Excluded actor has no reconstructed model.")
        excluded_names = [object_models[int(track_id)].model_name for track_id in excluded_ids]
        rendered_actor_states = []
        with contextlib.redirect_stdout(sys.stderr), torch.no_grad():
            for cam_id in selected_cameras:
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
                if request.get("full_front", False):
                    assert selected_cameras == [0] and not request.get("include_original")
                    width, height = 672, 384
                    intrinsic = template.get_intrinsic().copy()
                    intrinsic[0] *= width / template.image_width
                    intrinsic[1] *= height / template.image_height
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
                result = renderer.render(camera, gaussians, exclude_list=excluded_names)
                # Independently recover transforms actually used by the Gaussian
                # scene graph, rather than echoing the requested override.
                actual_states = []
                actor_cursor = 0
                for name in gaussians.graph_obj_list:
                    model = getattr(gaussians, name)
                    begin = actor_cursor
                    actor_cursor += int(model.get_xyz.shape[0])
                    if actor_cursor == begin:
                        continue
                    actual_pose = np.eye(4)
                    actual_pose[:3,:3] = quaternion_to_matrix(gaussians.obj_rots[begin].reshape(1,4))[0].cpu().numpy()
                    actual_pose[:3,3] = gaussians.obj_trans[begin].cpu().numpy()
                    actual_states.append(dict(track_id=int(model.track_id), world_pose=actual_pose.tolist()))
                if not rendered_actor_states:
                    rendered_actor_states = actual_states
                for value in actual_states:
                    if value["track_id"] in actor_overrides:
                        expected = override_world_pose(value["track_id"], camera)
                        np.testing.assert_allclose(value["world_pose"], expected, atol=2e-4, rtol=1e-5)
                images.append((result["rgb"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
                intrinsic4 = np.eye(4)
                intrinsic4[:3, :3] = intrinsic
                projection_mats.append(intrinsic4 @ camera_from_world @ world_from_lidar)
                if cam_id == 0:
                    actor_positions = gaussians.obj_trans.cpu().numpy() if gaussians.graph_obj_list else np.empty((0, 3))
                    if request.get("reference", False):
                        camera.set_extrinsic(template.get_extrinsic())
                        ref = renderer.render(camera, gaussians, exclude_list=excluded_names)["rgb"]
                        reference_front = (ref.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            torch.cuda.synchronize()

        packet = packet_dir / f"packet_{request.get('tag', index)}.npz"
        arrays = dict(images=np.stack(images), projection_mat=np.float32(projection_mats),
                      world_from_lidar=world_from_lidar, actor_positions=actor_positions,
                      timestamp=np.float64(timestamps[index]), log_ego_pose=reference_pose,
                      ego_from_lidar=ego_from_lidar, camera_ids=np.asarray(selected_cameras),
                      actor_state_ids=np.array([value['track_id'] for value in rendered_actor_states], dtype=np.int64),
                      actor_state_poses=np.array([value['world_pose'] for value in rendered_actor_states]).reshape(-1,4,4),
                      painted_actor_ids=np.array(list(actor_paint_counts),dtype=np.int64),
                      painted_gaussian_counts=np.array(list(actor_paint_counts.values()),dtype=np.int64))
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
