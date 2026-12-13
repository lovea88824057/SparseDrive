"""Regression checks for frame conversion, vehicle execution and actor placement."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np

from geometry import (advance_ego, trajectory_to_world, make_ego_from_lidar,
                      sensor_trajectory_to_ego)


def verify_geometry():
    pose = np.eye(4)
    straight = np.column_stack([np.zeros(6), np.arange(1, 7) * 2.5])
    next_pose, speed, control = advance_ego(pose, 5.0, straight, 0.5)
    np.testing.assert_allclose(next_pose[:2, 3], [2.5, 0], atol=1e-8)
    np.testing.assert_allclose(speed, 5.0)
    np.testing.assert_allclose(control["steering_rad"], 0)
    traced_pose,traced_speed,traced_control=advance_ego(pose,5.,straight,.5,return_trace=True)
    np.testing.assert_allclose(traced_pose,next_pose,atol=1e-12)
    np.testing.assert_allclose(traced_speed,speed,atol=1e-12)
    np.testing.assert_allclose(traced_control['substeps'][-1]['pose'],next_pose,atol=1e-12)
    assert all(a['time_s']<b['time_s'] for a,b in zip(traced_control['substeps'],traced_control['substeps'][1:]))
    right = straight.copy()
    right[:, 0] = np.arange(1, 7) * 0.4
    right_pose, _, _ = advance_ego(pose, 5.0, right, 0.5)
    assert right_pose[1, 3] < 0, "Right in LiDAR must turn right in vehicle frame."
    left = right.copy()
    left[:, 0] *= -1
    left_pose, _, _ = advance_ego(pose, 5.0, left, 0.5)
    np.testing.assert_allclose(left_pose[0, 3], right_pose[0, 3], atol=1e-8)
    np.testing.assert_allclose(left_pose[1, 3], -right_pose[1, 3], atol=1e-8)
    # A fast vehicle must not oversteer toward a short-horizon waypoint that
    # it passes before the next policy update.
    short = np.column_stack([np.arange(1, 7) * .06, np.arange(1, 7) * 1.5])
    fast_pose, _, _ = advance_ego(pose, 16.0, short, .5)
    lateral_error = abs(fast_pose[1, 3] + .04 * fast_pose[0, 3])
    assert lateral_error < .15, f"Short-lookahead overshoot: {lateral_error} m"
    world_from_lidar = np.array([[0, 1, 0, 10], [-1, 0, 0, 20],
                                [0, 0, 1, 1.84], [0, 0, 0, 1]])
    np.testing.assert_allclose(trajectory_to_world(np.array([[1, 2]]), world_from_lidar), [[12, 19, 1.84]])
    print("Geometry checks passed", flush=True)


def verify_sensor_reference():
    transform = make_ego_from_lidar(.985793)
    straight = np.column_stack([np.zeros(6), np.arange(1, 7)*2.5])
    converted = sensor_trajectory_to_ego(straight, transform)
    np.testing.assert_allclose(converted, np.column_stack([straight[:, 1], -straight[:, 0]]), atol=1e-12)
    # A forward sensor offset must not add offset/0.5 to commanded velocity.
    base, v0, _ = advance_ego(np.eye(4), 5., straight, .5)
    shifted, v1, _ = advance_ego(np.eye(4), 5., straight, .5, ego_from_lidar=transform)
    np.testing.assert_allclose(base, shifted, atol=1e-12)
    np.testing.assert_allclose(v0, v1, atol=1e-12)
    errors = []
    for speed, radius in [(5., 20.), (16., 40.), (5., 10.), (0., 20.)]:
        for direction in [-1, 1]:
            angle = speed*np.arange(1, 7)*.5/radius
            vehicle = np.column_stack([radius*np.sin(angle), direction*radius*(1-np.cos(angle))])
            yaw = direction*angle
            offset = transform[:2, 3]
            sensor = vehicle + np.column_stack([np.cos(yaw)*offset[0], np.sin(yaw)*offset[0]])
            lidar_plan = (sensor-offset) @ transform[:2, :2]
            known_yaw = sensor_trajectory_to_ego(lidar_plan, transform, future_yaw=yaw)
            np.testing.assert_allclose(known_yaw, vehicle, atol=1e-12)
            inferred = sensor_trajectory_to_ego(lidar_plan, transform)
            error = float(np.linalg.norm(inferred-vehicle, axis=-1).max())
            assert error < .005, f"Sensor-reference reconstruction error: {error} m"
            errors.append(error)
    print(json.dumps({"sensor_reference_passed": True, "turn_and_stop_cases": len(errors),
                      "max_reconstruction_error_m": max(errors)}), flush=True)


def verify_navigation():
    import torch
    from navigation import COMMANDS, encode_command
    from projects.mmdet3d_plugin.models.motion.decoder import HierarchicalPlanningDecoder
    expected = {"right": [1., 0., 0.], "left": [0., 1., 0.], "straight": [0., 0., 1.]}
    for name, one_hot in expected.items():
        np.testing.assert_array_equal(encode_command(name), one_hot)
    decoder = HierarchicalPlanningDecoder(ego_fut_ts=6, ego_fut_mode=6, use_rescore=False)
    trajectories = torch.arange(3*6*6*2, dtype=torch.float32).reshape(1,3,6,6,2).repeat(3,1,1,1,1)
    classes = torch.zeros(3, 3, 6)
    classes[:, :, 4] = 1
    det = dict(classification=[torch.zeros(3,1,1)], prediction=[torch.zeros(3,1,11)])
    motion = dict(classification=[torch.zeros(3,1,1)], prediction=[torch.zeros(3,1,1,6,2)])
    commands = torch.from_numpy(np.stack([encode_command(name) for name in COMMANDS]))
    _, selected = decoder.select(det, motion, classes, trajectories, dict(gt_ego_fut_cmd=commands))
    for index, name in enumerate(COMMANDS):
        torch.testing.assert_close(selected[index], trajectories[index,index,4])
    print("Navigation checks passed: right=[1,0,0], left=[0,1,0], straight=[0,0,1]; actual decoder selects all three correctly", flush=True)


def verify_collision_offset():
    import torch
    import projects.mmdet3d_plugin.models.motion.decoder as decoder
    batch, agents, modes, steps = 2, 2, 2, 6
    planning = decoder.HierarchicalPlanningDecoder(steps, modes)
    classes = torch.zeros(batch, modes)
    trajectory = torch.zeros(batch, modes, steps, 2)
    trajectory[..., 1] = torch.arange(1, steps + 1) * 2
    motion = torch.zeros(batch, agents, 1, steps, 2)
    anchors = torch.zeros(batch, agents, 11)
    anchors[..., 7] = 1
    captured = []
    collision_function = decoder.check_collision

    def capture(boxes, other):
        captured.append(boxes.clone())
        return torch.zeros(len(boxes), dtype=torch.bool)

    decoder.check_collision = capture
    try:
        planning.rescore(classes, trajectory, torch.zeros(batch, agents, 1), motion,
                         anchors, torch.ones(batch, agents), offset=.5)
    finally:
        decoder.check_collision = collision_function
    boxes = captured[0].reshape(batch, agents, 1, modes, steps, 7)
    torch.testing.assert_close(boxes[..., 0], torch.zeros_like(boxes[..., 0]), atol=1e-6, rtol=0)
    expected_y = trajectory[:, None, None, :, :, 1].expand(batch, agents, 1, modes, steps) + .5
    torch.testing.assert_close(boxes[..., 1], expected_y)
    torch.testing.assert_close(boxes[..., 3], torch.full_like(boxes[..., 3], 4.08 * 1.1))
    print("Collision box offset checks passed for every batch, agent, mode and timestep", flush=True)


def verify_aggregation(extension_path):
    """Compare real CUDA aggregation with fallback, including all image edges."""
    import importlib
    import importlib.util
    import sys
    import torch
    import projects.mmdet3d_plugin.ops as ops
    from projects.mmdet3d_plugin.models.blocks import DeformableFeatureAggregation

    name = "projects.mmdet3d_plugin.ops.deformable_aggregation_ext"
    spec = importlib.util.spec_from_file_location(name, extension_path)
    extension = importlib.util.module_from_spec(spec)
    sys.modules[name] = extension
    spec.loader.exec_module(extension)
    ops.deformable_aggregation_ext = extension
    aggregation = importlib.import_module("projects.mmdet3d_plugin.ops.deformable_aggregation")
    torch.manual_seed(7)
    maps = [torch.randn(2, 2, 8, 4, 8, device="cuda"),
            torch.randn(2, 2, 8, 2, 4, device="cuda")]
    coordinates = [-.02, 0., .001, .2, .5, .8, .999, 1., 1.02]
    points = [[x, y, 1.] for x in coordinates for y in coordinates]
    key_points = torch.tensor(points, device="cuda")[None, :, None].repeat(2, 1, 1, 1)
    projection = torch.eye(4, device="cuda")[None, None].repeat(2, 2, 1, 1)
    image_wh = torch.ones(2, 2, 2, device="cuda")
    normalized = DeformableFeatureAggregation.project_points(key_points, projection, image_wh)
    sampling = normalized.permute(0, 2, 3, 1, 4).contiguous()
    weights = torch.full((2, len(points), 1, 2, 2, 2), .25, device="cuda")
    expected = aggregation.DeformableAggregationFunction.apply(
        *ops.feature_maps_format(maps), sampling, weights)
    actual = DeformableFeatureAggregation.feature_sampling(maps, key_points, projection, image_wh)
    actual = actual.mean(dim=(2, 3)).squeeze(2)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    boundary = ((key_points[0, :, 0, :2] <= 0) | (key_points[0, :, 0, :2] >= 1)).any(-1)
    assert torch.count_nonzero(actual[:, boundary]) == 0
    print(json.dumps({"aggregation_native_parity_passed": True,
                      "cases": len(points) * 2,
                      "max_abs_error": float((actual - expected).abs().max())}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--collision", action="store_true")
    parser.add_argument("--navigation", action="store_true")
    parser.add_argument("--traffic", action="store_true")
    parser.add_argument("--aggregation-extension", help="Path to the original compiled aggregation .so")
    parser.add_argument("--output", default="/tmp/sparsedrive_bridge_verify")
    args = parser.parse_args()
    verify_geometry()
    verify_sensor_reference()
    if args.traffic:
        from traffic import verify_simple_rules
        print(json.dumps({'simple_rule_traffic':verify_simple_rules()}),flush=True)
    if args.navigation:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        verify_navigation()
    if args.aggregation_extension:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        verify_aggregation(args.aggregation_extension)
    if args.collision:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        verify_collision_offset()
    if args.attention:
        import sys
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from projects.mmdet3d_plugin.models.attention import FlashAttention
        torch.manual_seed(11)
        query = torch.randn(2, 5, 4, 16, device="cuda")
        kv = torch.randn(2, 7, 2, 4, 16, device="cuda")
        valid = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool, device="cuda")
        layer = FlashAttention(softmax_scale=0.3).eval()
        layer.fp16_enabled = False
        for causal, padding in [(False, None), (False, valid), (True, valid)]:
            actual, _ = layer(query, kv, causal=causal, key_padding_mask=padding)
            key, value = kv.unbind(2)
            scores = query.transpose(1, 2) @ key.transpose(1, 2).transpose(-1, -2) * 0.3
            mask = torch.ones((2, 1, 5, 7), device="cuda", dtype=torch.bool)
            if padding is not None:
                mask &= padding[:, None, None, :]
            if causal:
                mask &= torch.ones(5, 7, device="cuda", dtype=torch.bool).tril()
            expected = (scores.masked_fill(~mask, -float("inf")).softmax(-1) @ value.transpose(1, 2)).transpose(1, 2)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        print("SDPA reference checks passed (cross attention, valid-key masks, causal masks, custom scale)", flush=True)
    if not args.render:
        return
    from run import GaussianWorker
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = SimpleNamespace(sg_root="/home/wenggongyu/sg_run",
                             sg_python="/home/wenggongyu/miniconda3/envs/sg/bin/python",
                             sg_config="configs/example/waymo_train_002_12gb.yaml")
    worker = GaussianWorker(config, output)
    try:
        original = np.asarray(worker.info["log_ego_poses"][0])
        shifted = original.copy()
        shifted[:3, 3] += original[:3, 1] * 0.5
        packet_a, seconds_a = worker.render(0, original, "original")
        packet_b, seconds_b = worker.render(0, shifted, "shifted")
        assert packet_a["images"].shape == (3, 256, 704, 3)
        assert np.isfinite(packet_b["projection_mat"]).all()
        np.testing.assert_allclose(packet_a["projection_mat"], packet_b["projection_mat"], atol=1e-4)
        np.testing.assert_allclose(packet_a["actor_positions"], packet_b["actor_positions"], atol=1e-5)
        image_delta = np.abs(packet_a["images"].astype(float) - packet_b["images"].astype(float)).mean()
        assert image_delta > 0
        imageio.imwrite(output / "view_shift_comparison.jpg", np.concatenate([packet_a["images"][0], packet_b["images"][0]], axis=0))
        summary = {"geometry_passed": True, "same_time_actor_invariance_passed": True,
                   "rig_projection_invariance_passed": True, "render_shape": list(packet_b["images"].shape),
                   "view_difference_mae_255": float(image_delta), "render_seconds": [seconds_a, seconds_b],
                   "sg_iteration": worker.info["iteration"], "frames": len(worker.info["timestamps"])}
        (output / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
