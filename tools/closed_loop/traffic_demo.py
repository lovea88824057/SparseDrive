"""One reconstructed car reacts to ego; scripted controls and SparseDrive demo."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from geometry import advance_ego
from run import GaussianWorker, build_policy, infer, make_parser
from traffic import (RoadPath, VehicleState, SimpleRuleConfig, simple_rule_step,
                     vehicle_entity, boxes_overlap, yaw_rotation, verify_simple_rules)


def project_box(image, packet, entity, height=1.56):
    pose=entity['world_pose'].copy()
    pose[2,3]+=height/2
    corners=np.array([[x,y,z,1.] for z in [-height/2,height/2]
                     for y in [-entity['width']/2,entity['width']/2]
                     for x in [-entity['length']/2,entity['length']/2]])
    corners=corners @ pose.T
    projection=packet['projection_mat'][0] @ np.linalg.inv(packet['world_from_lidar'])
    projected=corners @ projection.T
    if np.any(projected[:,2]<.5):return
    uv=np.int32(np.clip(projected[:,:2]/projected[:,2:3],-10000,10000))
    for a,b in [(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)]:
        cv2.line(image,tuple(uv[a]),tuple(uv[b]),(70,230,90),1,cv2.LINE_AA)
    x,y=np.clip(uv.mean(0).astype(int),[0,20],[703,245])
    cv2.putText(image,'Ego: state overlay',(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,.4,(70,230,90),1,cv2.LINE_AA)


def draw_frame(packet, observer, road, ego, npc_entity, t, name, decision, initial_distance):
    canvas=np.full((720,1408,3),22,np.uint8)
    left=cv2.cvtColor(packet['images'][0],cv2.COLOR_RGB2BGR)
    right=cv2.cvtColor(observer['images'][0],cv2.COLOR_RGB2BGR)
    project_box(right,observer,ego)
    canvas[35:291,:704]=left;canvas[35:291,704:]=right
    cv2.putText(canvas,'Ego FRONT (model input)',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(canvas,'Observer: rendered follower + ego box overlay',(712,25),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1,cv2.LINE_AA)
    low_x=road.points[0,0]+initial_distance-42
    high_x=low_x+152
    center_y=road.points[:,1].mean()
    def pixels(points):
        points=np.asarray(points)
        return np.int32(np.column_stack([35+(points[:,0]-low_x)/(high_x-low_x)*850,
                                        650-(points[:,1]-(center_y-9))/18*300]))
    cv2.polylines(canvas,[pixels(road.points)],False,(150,150,150),2,cv2.LINE_AA)
    for entity,color,label in [(ego,(70,230,90),'ego'),(npc_entity,(50,170,250),'reactive NPC')]:
        box=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[entity['length']/2,entity['width']/2]
        box=box @ entity['world_pose'][:2,:2].T+entity['world_pose'][:2,3]
        cv2.polylines(canvas,[pixels(box)],True,color,2,cv2.LINE_AA)
        center=pixels(entity['world_pose'][None,:2,3])[0]
        cv2.putText(canvas,label,tuple(center+[0,-12]),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    lines=[name,f'Time {t:.2f} s',f'Ego speed {ego["speed"]:.2f} m/s',
           f'NPC speed {npc_entity["speed"]:.2f} m/s',f'Rule: {decision.get("mode","initial")}',
           'Gap: --' if decision.get('gap_m') is None else f'Bumper gap {decision["gap_m"]:.2f} m',
           f'Leader id: {decision.get("leader_id")}', 'NPC: simple rules, not IDM',
           'Staged follower encounter']
    for i,line in enumerate(lines):
        cv2.putText(canvas,line,(930,335+36*i),cv2.FONT_HERSHEY_SIMPLEX,.52,(230,230,230),1,cv2.LINE_AA)
    cv2.putText(canvas,'Approximate road path / lateral axis magnified',(30,702),cv2.FONT_HERSHEY_SIMPLEX,.5,(180,180,180),1,cv2.LINE_AA)
    return canvas


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--scratch',required=True)
    parser.add_argument('--track-id',type=int,default=6)
    parser.add_argument('--steps',type=int,default=12)
    parser.add_argument('--start-index',type=int,default=40)
    parser.add_argument('--without-model',action='store_true',help='Only run the two scripted validation cases')
    options=parser.parse_args()
    out=Path(options.output).resolve();out.mkdir(parents=True,exist_ok=True)
    work=Path(options.scratch).resolve();work.mkdir(parents=True,exist_ok=True)
    args=make_parser().parse_args(['--output',str(out),'--scratch',str(work),'--lidar-forward','.985793'])
    torch.set_num_threads(4);torch.manual_seed(0);torch.backends.cudnn.deterministic=True
    numeric=verify_simple_rules();(out/'rule_unit_checks.json').write_text(json.dumps(numeric,indent=2))
    worker=GaussianWorker(args,work)
    model=None
    try:
        (out/'scene.json').write_text(json.dumps(worker.info))
        catalog=worker.actor_catalog();(out/'actor_catalog.json').write_text(json.dumps(catalog,indent=2))
        metadata={a['track_id']:a for a in catalog['actors']}
        actor=metadata[options.track_id]
        if actor['category']!='vehicle' or actor['gaussian_count']<=0:raise ValueError('Choose a reconstructed vehicle.')
        poses=np.array(worker.info['log_ego_poses']);times=np.array(worker.info['timestamps'])
        road=RoadPath(poses[:,:3,3]);start=options.start_index
        if start<20:raise ValueError('Need earlier road path to place the follower and observer.')
        indices=[start]
        for _ in range(options.steps):
            index=int(np.argmin(abs(times-times[indices[-1]]-.5)))
            if index<=indices[-1]:raise ValueError('Rollout exceeds reconstruction time range.')
            indices.append(index)
        if not (actor['start_frame']<=worker.info['source_frame_ids'][start] and actor['end_frame']>=worker.info['source_frame_ids'][indices[-1]]):
            raise ValueError('Selected actor is not reconstructed throughout the rollout.')
        actor_maps=[{a['track_id']:np.array(a['world_pose']) for a in entry['actors']} for entry in catalog['tracks']]
        source_pose=actor_maps[start][options.track_id]
        source_yaw=np.arctan2(source_pose[1,0],source_pose[0,0])
        tilt=yaw_rotation(-source_yaw) @ source_pose[:3,:3]
        initial_distance=road.project(poses[start,:3,3])[0]
        speed=float(np.linalg.norm(poses[start,:2,3]-poses[start-5,:2,3])/(times[start]-times[start-5]))
        initial=VehicleState(options.track_id,initial_distance-30.,speed,speed,actor['length'],actor['width'],
                             float(source_pose[2,3]-poses[start,2,3]))
        configuration=dict(selected_actor=actor,initial_state=asdict(initial),rule_parameters=asdict(SimpleRuleConfig()),
            staged=True,initial_center_distance_behind_ego_m=30.,path_source='recorded ego centerline',
            ego_box_center_offset_forward_m=1.5,ego_initial_speed_mps=speed,
            ego_source='scripted controls or SparseDrive',start_index=start,steps=options.steps)
        (out/'scenario.json').write_text(json.dumps(configuration,indent=2))

        def override(state):
            pose=state.world_pose(road,tilt)
            return [dict(track_id=state.track_id,world_pose=pose.tolist(),velocity_world=(pose[:3,0]*state.speed).tolist())]

        def observer_pose(state):
            point,yaw=road.sample(state.distance-20.)
            pose=np.eye(4);pose[:3,:3]=yaw_rotation(yaw);pose[:3,3]=point
            return pose

        # Baseline, removed actor, and moved actor at one identical camera pose.
        observer_initial=observer_pose(initial)
        base,_=worker.render(start,observer_initial,'proof_original',camera_ids=[0])
        hidden,_=worker.render(start,observer_initial,'proof_hidden',camera_ids=[0],exclude_actor_ids=[initial.track_id])
        moved,_=worker.render(start,observer_initial,'proof_moved',camera_ids=[0],actor_overrides=override(initial))
        restored,_=worker.render(start,observer_initial,'proof_restored',camera_ids=[0])
        shifted_view=observer_initial.copy();shifted_view[1,3]+=.5
        shifted,_=worker.render(start,shifted_view,'proof_viewshift',camera_ids=[0],actor_overrides=override(initial))
        def rendered_pose(packet):
            return packet['actor_state_poses'][list(packet['actor_state_ids']).index(initial.track_id)]
        pose_error=float(abs(rendered_pose(moved)-initial.world_pose(road,tilt)).max())
        invariant_error=float(abs(rendered_pose(shifted)-rendered_pose(moved)).max())
        pixel_change=float(abs(moved['images'].astype(float)-base['images'].astype(float)).mean())
        moved_vs_hidden=float(abs(moved['images'].astype(float)-hidden['images'].astype(float)).mean())
        restored_delta=int(abs(restored['images'].astype(int)-base['images'].astype(int)).max())
        assert pose_error<2e-4 and invariant_error<2e-4 and pixel_change>.01 and moved_vs_hidden>.01 and restored_delta==0
        proof=dict(actual_actor_pose_max_error=pose_error,observer_invariance_max_error=invariant_error,
            changed_view_mae_255=pixel_change,moved_vs_hidden_mae_255=moved_vs_hidden,restore_max_pixel_error=restored_delta)
        (out/'renderer_checks.json').write_text(json.dumps(proof,indent=2))
        imageio.imwrite(out/'actor_override_check.jpg',np.concatenate([base['images'][0],hidden['images'][0],moved['images'][0]],axis=0))
        print('ACTOR_RENDER_CHECKS',json.dumps(proof),flush=True)

        def logged_entities(timestamp):
            left=max(0,min(int(np.searchsorted(times,timestamp,side='right')-1),len(times)-2));right=left+1
            fraction=float(np.clip((timestamp-times[left])/(times[right]-times[left]),0,1))
            values=[]
            for track_id in actor_maps[left].keys() & actor_maps[right].keys():
                if track_id==initial.track_id:continue
                a,b=actor_maps[left][track_id],actor_maps[right][track_id]
                pose=a.copy();pose[:3,3]=a[:3,3]*(1-fraction)+b[:3,3]*fraction
                velocity=np.linalg.norm(b[:2,3]-a[:2,3])/(times[right]-times[left])
                meta=metadata[track_id]
                values.append(vehicle_entity(track_id,pose,velocity,meta['length'],meta['width']))
            return values

        cases=['ego_cruise','ego_brake_release']+([] if options.without_model else ['sparsedrive_ego'])
        summaries=[]
        for name in cases:
            folder=out/name;folder.mkdir(exist_ok=True)
            ego_pose=poses[start].copy();ego_speed=speed;ego_distance=initial_distance;state=initial
            if name=='sparsedrive_ego':
                if model is None:model=build_policy(args,work)
                model.head.det_head.instance_bank.reset();model.head.map_head.instance_bank.reset()
                model.head.motion_plan_head.instance_queue.reset()
                for index in [start-20,start-15,start-10,start-5]:
                    historical=replace(initial,distance=initial.distance-initial.speed*(times[start]-times[index]))
                    packet,_=worker.render(index,poses[index],f'{name}_warm_{index}',actor_overrides=override(historical))
                    infer(model,packet,'straight')
            writer=imageio.get_writer(str(folder/'interaction.mp4'),fps=2,codec='libx264',quality=8)
            rows=[];dense=[];decision=dict(mode='initial',gap_m=None,leader_id=None);collision_steps=0
            try:
                for k,index in enumerate(indices):
                    elapsed=float(times[index]-times[start])
                    packet,_=worker.render(index,ego_pose,f'{name}_{k:03d}',actor_overrides=override(state))
                    observer,_=worker.render(index,observer_pose(state),f'{name}_observer_{k:03d}',camera_ids=[0],actor_overrides=override(state))
                    current_pose=state.world_pose(road,tilt)
                    error=float(abs(rendered_pose(packet)-current_pose).max())
                    assert error<2e-4
                    ego=vehicle_entity(-1,ego_pose,ego_speed,4.08,1.73,1.5)
                    npc=vehicle_entity(state.track_id,current_pose,state.speed,state.length,state.width)
                    row=dict(index=index,time_s=elapsed,ego_pose=ego_pose.tolist(),ego_speed=ego_speed,
                        npc_state=asdict(state),npc_pose=current_pose.tolist(),rule=decision,
                        rendered_pose_max_error=error,overlap=boxes_overlap(ego,npc))
                    if name=='sparsedrive_ego' and k<len(indices)-1:
                        plan,result=infer(model,packet,'straight')
                        row.update(plan_lidar=plan.tolist(),navigation=result['navigation_audit'])
                    frame=draw_frame(packet,observer,road,ego,npc,elapsed,name,decision,initial_distance)
                    writer.append_data(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                    cv2.imwrite(str(folder/f'frame_{k:03d}.jpg'),frame)
                    rows.append(row);(folder/'rollout.json').write_text(json.dumps(rows,indent=2))
                    if k==len(indices)-1:break
                    dt=float(times[indices[k+1]]-times[index]);count=max(1,int(np.ceil(dt/.05)));sub_dt=dt/count
                    ego_trace=None
                    if name=='sparsedrive_ego':
                        _,_,control=advance_ego(ego_pose,ego_speed,plan,dt,ego_from_lidar=packet['ego_from_lidar'],return_trace=True)
                        ego_trace=control['substeps'];assert len(ego_trace)==count
                    for substep in range(count):
                        t=elapsed+substep*sub_dt
                        surrounding=logged_entities(times[index]+substep*sub_dt)
                        surrounding.append(vehicle_entity(-1,ego_pose,ego_speed,4.08,1.73,1.5))
                        next_state,decision=simple_rule_step(state,road,surrounding,sub_dt)
                        if ego_trace is None:
                            acceleration=(-4. if 1<=t<3 else 2. if 3<=t<7 else 0.) if name=='ego_brake_release' else 0.
                            next_speed=min(speed,max(0.,ego_speed+acceleration*sub_dt))
                            ego_distance+=.5*(ego_speed+next_speed)*sub_dt
                            point,yaw=road.sample(ego_distance)
                            ego_pose=np.eye(4);ego_pose[:3,:3]=yaw_rotation(yaw);ego_pose[:3,3]=point;ego_speed=next_speed
                        else:
                            ego_pose=np.array(ego_trace[substep]['pose']);ego_speed=ego_trace[substep]['speed_mps']
                        state=next_state
                        ego=vehicle_entity(-1,ego_pose,ego_speed,4.08,1.73,1.5)
                        npc=vehicle_entity(state.track_id,state.world_pose(road,tilt),state.speed,state.length,state.width)
                        current_others=logged_entities(times[index]+(substep+1)*sub_dt)
                        collisions=[entity['track_id'] for entity in current_others if boxes_overlap(npc,entity)]
                        if boxes_overlap(npc,ego):collisions.append(-1)
                        collision_steps+=bool(collisions)
                        dense.append(dict(time_s=t+sub_dt,npc_speed=state.speed,ego_speed=ego_speed,
                            npc_distance=state.distance,npc_pose=npc['world_pose'].tolist(),
                            ego_pose=ego_pose.tolist(),collision_ids=collisions,**decision))
                    (folder/'physics.json').write_text(json.dumps(dense,indent=2))
                cv2.imwrite(str(folder/'preview.jpg'),frame)
            finally:writer.close()
            summary=dict(case=name,controlled_actor=state.track_id,ego_driver='SparseDrive' if name=='sparsedrive_ego' else 'scripted validation control',
                staged=True,simulation_seconds=rows[-1]['time_s'],initial_npc_speed=initial.speed,
                final_npc_speed=state.speed,minimum_npc_speed=min(r['npc_speed'] for r in dense),
                braking_steps=sum(r['acceleration']<-.01 for r in dense),accelerating_steps=sum(r['acceleration']>.01 for r in dense),
                ego_leader_steps=sum(r['leader_id']==-1 for r in dense),collision_substeps=collision_steps,
                minimum_observed_gap_m=min((r['gap_m'] for r in dense if r['gap_m'] is not None),default=None),
                max_rendered_pose_error=max(r['rendered_pose_max_error'] for r in rows))
            (folder/'summary.json').write_text(json.dumps(summary,indent=2));summaries.append(summary)
            (out/'summary.json').write_text(json.dumps(summaries,indent=2))
            print('TRAFFIC_CASE_COMPLETE',json.dumps(summary),flush=True)
        if len(cases)>=2:
            a=json.loads((out/cases[0]/'physics.json').read_text());b=json.loads((out/cases[1]/'physics.json').read_text())
            difference=max(abs(x['npc_speed']-y['npc_speed']) for x,y in zip(a,b))
            assert difference>2. and summaries[1]['braking_steps']>0 and summaries[1]['accelerating_steps']>0
            assert all(summary['collision_substeps']==0 for summary in summaries)
            (out/'counterfactual_checks.json').write_text(json.dumps(dict(passed=True,only_intervention='ego longitudinal acceleration profile',
                identical_npc_initial_state=True,maximum_npc_speed_difference=difference,
                brake_then_recover=True,zero_box_overlap_in_completed_cases=True),indent=2))
        print('REACTIVE_TRAFFIC_DEMO_COMPLETE',flush=True)
    finally:worker.close()


if __name__=='__main__':main()
