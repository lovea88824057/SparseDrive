"""Waymo 002 scripted vehicle experiments. Run with the bridge Python."""
import argparse
import json
from pathlib import Path
import tempfile

import imageio.v2 as imageio
import numpy as np
import torch

from geometry import advance_ego, sensor_trajectory_to_ego
from run import GaussianWorker, build_policy, infer, make_parser
from scenario import ScriptedCar, verify_scenarios
from traffic import RoadPath, boxes_overlap, vehicle_entity

START = 20
CASES = Path(__file__).resolve().parent / 'suv_cases'


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda a: a.tolist()))


def check_color(worker, folder, pose, override, excluded):
    original = override.copy()
    original.pop('appearance', None)
    samples = []
    for name, spec in [('before', original), ('tint', override), ('restore', original)]:
        pkt, _ = worker.render(START, pose, name, actor_overrides=[spec],
                               exclude_actor_ids=excluded, camera_ids=[0])
        samples.append(pkt)
    a, b, c = samples
    for key in ('projection_mat', 'actor_state_poses'):
        np.testing.assert_allclose(a[key], b[key], atol=2e-4)
    raw, color, restored = [x['images'][0] for x in samples]
    delta = np.abs(raw.astype(int) - color)
    restored_error = int(np.abs(raw.astype(int) - restored).max())
    count = int(b['painted_gaussian_counts'].sum())
    stats = dict(painted=count, pixels=int((delta.max(2) > 5).sum()),
                 restore_max=restored_error, max_delta=int(delta.max()))
    print('color check', stats, flush=True)
    save(folder / 'color_check.json', stats)
    imageio.imwrite(folder / 'before_after.png', np.hstack([raw, color]))
    if not count or not stats['pixels'] or restored_error > 1:
        raise RuntimeError('Check SUV visibility and color hook: ' + str(stats))


def rollout(worker, model, cfg, catalog, folder, mode, steps, proof, adapter=None, images=True,
            choose=None):
    if choose is not None and adapter is not None:
        raise ValueError('Use one policy at a time')
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / 'config.json', cfg)
    poses = np.array(worker.info['log_ego_poses'])
    times = np.array(worker.info['timestamps'])
    road = RoadPath(poses[:, :3, 3])
    indices = list(range(0, START + 5 * steps + 1, 5))
    if steps < 1 or indices[-1] >= len(times):
        raise ValueError('Rollout exceeds clip')
    def speed_at(i):
        return np.linalg.norm(poses[i, :2, 3] - poses[i-5, :2, 3]) / (times[i] - times[i-5])

    track = cfg['asset_track_id']
    excluded = cfg.get('exclude_actor_ids', [])
    meta = {a['track_id']: a for a in catalog['actors']}
    asset = meta[track]
    actors = [{a['track_id']: np.array(a['world_pose']) for a in entry['actors']}
              for entry in catalog['tracks']]
    if track in excluded or any(track not in actors[i] for i in indices):
        raise ValueError('Choose a visible asset for the entire warmup and rollout')
    pose, speed = poses[START].copy(), speed_at(START)
    car = ScriptedCar(cfg, road, road.arc[START], speed, asset, actors[START][track], pose[2, 3])
    if proof and cfg.get('appearance', {}).get('strength', 0) > 0:
        check_color(worker, folder, pose, car.at(0)['override'], excluded)
    torch.manual_seed(0)
    model.head.det_head.instance_bank.reset()
    model.head.map_head.instance_bank.reset()
    model.head.motion_plan_head.instance_queue.reset()
    rows = []
    for i in indices:
        t = float(times[i] - times[START])
        npc = car.at(t)
        if not 0 <= npc['distance'] <= road.arc[-1]:
            raise ValueError('SUV outside reconstructed road')
        packet, _ = worker.render(i, poses[i] if i < START else pose, f'suv_{i}',
                                  actor_overrides=[npc['override']], exclude_actor_ids=excluded)
        plan, output = infer(model, packet, 'straight')
        if i < START:
            continue
        raw_plan = plan.copy()
        decision = None
        if choose is not None:
            plan, decision = choose(output, i, i != indices[-1])
        if adapter is not None:
            plan = adapter(raw_plan.copy(), speed)
        converted = sensor_trajectory_to_ego(plan, packet['ego_from_lidar'])
        s, left = road.project(pose[:2, 3])
        target = vehicle_entity(track, npc['world_pose'], npc['speed'], asset['length'], asset['width'])
        ego = vehicle_entity(-1, pose, speed, 4.08, 1.73, 1.5)
        overlap = [k for k, p in actors[i].items() if k != track and k not in excluded
                   and boxes_overlap(target, vehicle_entity(k, p, 0., meta[k]['length'], meta[k]['width']))]
        if boxes_overlap(target, ego):
            overlap.append(-1)
        actual = packet['actor_state_poses'][list(packet['actor_state_ids']).index(track)]
        np.testing.assert_allclose(actual, npc['world_pose'], atol=2e-4, rtol=1e-5)
        status = model.head.motion_plan_head.instance_queue.prev_ego_status[0, 0]
        rows.append(dict(t=t, frame=i, pose=pose, ego_speed=speed, ego_s=s, ego_left=left,
                         npc=npc, overlap=overlap, raw_plan=raw_plan, plan=plan, vehicle_plan=converted,
                         desired_speed=np.linalg.norm(converted[0]) / .5,
                         predicted_status=status.detach().cpu().tolist(),
                         nav=output['navigation_audit'], rendered_pose=actual))
        if decision is not None:
            rows[-1]['decision'] = decision
        if images:
            imageio.imwrite(folder / f'{i}.png', packet['images'][0])
        if i == indices[-1]:
            break
        dt = times[i+5] - times[i]
        if mode == 'log':
            pose, speed = poses[i+5].copy(), speed_at(i+5)
        else:
            pose, speed, ctrl = advance_ego(pose, speed, plan, dt,
                                            ego_from_lidar=packet['ego_from_lidar'], return_trace=True)
            rows[-1]['control'] = ctrl
    save(folder / 'rollout.json', rows)
    print(folder.name, mode, len(rows), 'final speed', speed, 'left', left,
          'overlaps', [r['overlap'] for r in rows if r['overlap']], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--case', type=Path, help='One JSON file; default: all five cases')
    parser.add_argument('--ego-mode', choices=['log', 'policy', 'both'], default='both')
    parser.add_argument('--steps', type=int, default=8)
    opt = parser.parse_args()
    out = opt.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    modes = ['log', 'policy'] if opt.ego_mode == 'both' else [opt.ego_mode]
    names = ['lead_cruise', 'lead_brake', 'side_cruise', 'cutin', 'cutout']
    files = [opt.case.resolve()] if opt.case else [CASES / (name + '.json') for name in names]
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    save(out / 'unit.json', verify_scenarios())
    with tempfile.TemporaryDirectory(prefix='suv_') as tmp:
        args = make_parser().parse_args(['--output', str(out), '--scratch', tmp,
                                         '--lidar-forward', '.985793'])
        worker = GaussianWorker(args, Path(tmp))
        try:
            catalog = worker.actor_catalog()
            model = build_policy(args, Path(tmp))
            for mode in modes:
                for path in files:
                    folder = out / mode / path.stem
                    print('running', folder, flush=True)
                    rollout(worker, model, json.loads(path.read_text()), catalog, folder,
                            mode, opt.steps, mode == modes[0] and path == files[0])
        finally:
            worker.close()


if __name__ == '__main__':
    main()
