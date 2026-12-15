"""Waymo 002 full-front Street Gaussians -> SimWAM -> bicycle -> rerender."""
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from grpo_head import TEST, config, score
from suv_demo import START, GaussianWorker, make_parser, save, ScriptedCar
from geometry import advance_ego
from traffic import RoadPath, VehicleState, simple_rule_step, boxes_overlap, vehicle_entity


def episode(worker, catalog, policy, case, folder, steps=8, images=True):
    folder.mkdir(exist_ok=False, parents=True)
    follower = case[0] == 'follower'
    cfg = config(('lead_cruise', -15) if follower else case)
    save(folder/'config.json',cfg)
    poses = np.array(worker.info['log_ego_poses'])
    times = np.array(worker.info['timestamps'])
    road = RoadPath(poses[:,:3,3])
    pose = poses[START].copy()
    def v(i):
        return np.linalg.norm(poses[i,:2,3]-poses[i-5,:2,3])/(times[i]-times[i-5])
    speed = v(START)
    acc = (speed-v(START-5))/(times[START]-times[START-5])
    lat_acc = 0.
    track = cfg['asset_track_id']
    meta = next(a for a in catalog['actors'] if a['track_id']==track)
    source = next(a for a in catalog['tracks'][START]['actors'] if a['track_id']==track)
    car = ScriptedCar(cfg,road,road.arc[START],speed,meta,np.array(source['world_pose']),pose[2,3])
    if follower:
        state = VehicleState(track, car.initial_distance, speed+2, speed+2, car.length, car.width, car.center_height)
    rows = []
    for k in range(steps+1):
        i = START+5*k
        t = times[i]-times[START]
        if follower:
            world = state.world_pose(road,car.tilt)
            override = dict(track_id=track,world_pose=world.tolist(),
                            velocity_world=(state.speed*world[:3,0]).tolist(),appearance=cfg['appearance'])
            npc = dict(world_pose=world,distance=state.distance,speed=state.speed,left_m=0.,mode='reactive',override=override)
        else:
            npc = car.at(t)
        packet,render_s = worker.render(i,pose,'simfront',actor_overrides=[npc['override']],
            exclude_actor_ids=cfg['exclude_actor_ids'], camera_ids=[0], full_front=True)
        actual = packet['actor_state_poses'][list(packet['actor_state_ids']).index(track)]
        np.testing.assert_allclose(actual,npc['world_pose'],atol=2e-4,rtol=1e-5)
        image = packet['images'][0]
        proprio = [float(speed),0.,float(acc),float(lat_acc),0.,1.,0.,0.]
        start = time.perf_counter()
        path = policy(image,proprio,k<steps)
        elapsed = time.perf_counter()-start
        # NAVSIM forward/left -> controller right/forward, no virtual lever arm.
        plan = np.stack([-path[:6,1],path[:6,0]],axis=1)
        np.testing.assert_allclose(plan[:,[1,0]]*[1,-1],path[:6,:2])
        s,left = road.project(pose[:2,3])
        ego = vehicle_entity(-1,pose,speed,4.08,1.73,1.5)
        target = vehicle_entity(track,actual,npc['speed'],car.length,car.width)
        row = dict(t=t,frame=i,pose=pose,ego_speed=speed,ego_s=s,ego_left=left,npc=npc,
                   overlap=[-1] if boxes_overlap(target,ego) else [],plan=plan,vehicle_plan=path[:6,:2],
                   raw_xyh=path,proprio=proprio,render_s=render_s,inference_s=elapsed,rendered_pose=actual)
        rows.append(row)
        if images:
            Image.fromarray(image).save(folder/f'{i}.png')
        if k == steps:
            break
        dt = times[i+5]-times[i]
        old_speed, old_pose = speed,pose
        pose,speed,ctrl = advance_ego(pose,speed,plan,dt,return_trace=True)
        row['control'] = ctrl
        acc = (speed-old_speed)/dt
        rot = old_pose[:3,:3].T @ pose[:3,:3]
        lat_acc = (speed+old_speed)*.5*np.arctan2(rot[1,0],rot[0,0])/dt
        if follower:
            decisions = []
            prev = 0.
            for point in ctrl['substeps']:
                state,d = simple_rule_step(state,road,[ego],point['time_s']-prev)
                prev = point['time_s']
                decisions.append(d)
                ego = vehicle_entity(-1,point['pose'],point['speed_mps'],4.08,1.73,1.5)
            row['agent_decisions'] = decisions
        if k == 0:
            print(case, 'first XYH',path[[0,-1]].tolist(),'seconds',elapsed)
    save(folder/'rollout.json',rows)
    stats = score(rows)
    stats.update(inference_s=float(np.mean([r['inference_s'] for r in rows])),
                 render_s=float(np.mean([r['render_s'] for r in rows])))
    print(case,stats,flush=True)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('/mnt/d/Git/SimWAM'))
    p.add_argument('--base',type=Path,default=Path('/mnt/d/SparseDrive_runs'))
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--gpu-gb',type=float,default=4.0)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--bias-patch', type=Path, help='Optional SimWAM action-head patch')
    opt = p.parse_args()
    root = opt.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(opt.repo/'wsl'))
    from waymo_policy import load,predict
    torch.set_num_threads(4)
    args = make_parser().parse_args(['--output',str(root),'--scratch',str(root)])
    ctx = None if opt.probe else torch.load(opt.base/'umt5/context.pt',weights_only=True)['context'].cuda()
    worker = GaussianWorker(args,root)
    try:
        catalog = worker.actor_catalog()
        print('scene ready',worker.info['iteration'],torch.cuda.mem_get_info())
        model = load(opt.base/'simwam_int8',opt.gpu_gb)
        if opt.bias_patch:
            patch = torch.load(opt.bias_patch, map_location='cpu', weights_only=True)
            layer = model.action_expert.head
            if (patch['key'] != 'action_expert.head.bias'
                    or not torch.equal(patch['before'], layer.bias.cpu())
                    or not torch.equal(patch['before'][1:], patch['after'][1:])
                    or not torch.isfinite(patch['after']).all()):
                raise ValueError('Patch does not match this base model')
            layer.bias.copy_(patch['after'])
        def policy(image,proprio,active):
            return predict(model,image,proprio,ctx)
        cases = TEST[:1] if opt.probe else TEST+[('follower',-15)]
        report = dict(context='zero-debug' if opt.probe else 'umt5',steps=2,seed=42,results={})
        report['bias_patch'] = str(opt.bias_patch) if opt.bias_patch else None
        for case in cases:
            report['results'][case[0]] = episode(worker,catalog,policy,case,root/case[0],1 if opt.probe else 8)
            report['peak_policy_gib'] = torch.cuda.max_memory_allocated()/2**30
            save(root/'evaluation.json',report)
    finally:
        worker.close()


if __name__ == '__main__':
    main()
