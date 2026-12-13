"""Simple, state-based reactive traffic on a fixed road path; no learned policy."""
from dataclasses import dataclass, replace

import numpy as np


def yaw_rotation(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])


class RoadPath:
    """Logged ego centerline used as an explicit approximate lane path."""
    def __init__(self, points):
        points=np.asarray(points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
            raise ValueError('Expected at least two finite XYZ road points.')
        lengths=np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1)
        keep=np.r_[True,lengths>1e-6]
        self.points=points[keep]
        self.segments=np.diff(self.points[:,:2],axis=0)
        self.lengths=np.linalg.norm(self.segments,axis=1)
        if len(self.lengths)==0: raise ValueError('Road path has no length.')
        self.arc=np.r_[0,np.cumsum(self.lengths)]

    def sample(self, distance):
        if distance < -1e-8 or distance > self.arc[-1]+1e-8:
            raise ValueError('Vehicle left the available road path.')
        s=float(np.clip(distance,0,self.arc[-1]))
        index=min(int(np.searchsorted(self.arc,s,side='right')-1),len(self.lengths)-1)
        fraction=(s-self.arc[index])/self.lengths[index]
        point=self.points[index]*(1-fraction)+self.points[index+1]*fraction
        tangent=self.segments[index]/self.lengths[index]
        return point,float(np.arctan2(tangent[1],tangent[0]))

    def project(self, point):
        point=np.asarray(point)[:2]
        fraction=np.clip(np.sum((point-self.points[:-1,:2])*self.segments,axis=1)/self.lengths**2,0,1)
        closest=self.points[:-1,:2]+fraction[:,None]*self.segments
        i=int(np.argmin(np.sum((closest-point)**2,axis=1)))
        unit=self.segments[i]/self.lengths[i]
        lateral=float(np.dot(point-closest[i],[-unit[1],unit[0]]))
        return float(self.arc[i]+fraction[i]*self.lengths[i]),lateral


@dataclass(frozen=True)
class VehicleState:
    track_id: int
    distance: float
    speed: float
    target_speed: float
    length: float
    width: float
    center_height: float

    def world_pose(self, path, tilt=None):
        point,yaw=path.sample(self.distance)
        pose=np.eye(4)
        pose[:3,:3]=yaw_rotation(yaw) @ (np.eye(3) if tilt is None else tilt)
        pose[:3,3]=point+[0,0,self.center_height]
        return pose


@dataclass(frozen=True)
class SimpleRuleConfig:
    minimum_gap: float=3.0
    time_headway: float=1.2
    maximum_acceleration: float=1.5
    comfortable_braking: float=3.0
    emergency_braking: float=6.0
    caution_ttc: float=4.0
    emergency_ttc: float=1.5
    lane_margin: float=.3


def vehicle_entity(track_id, pose, speed, length, width, center_offset=0.):
    pose=np.asarray(pose,dtype=float).copy()
    pose[:3,3]+=pose[:3,0]*center_offset
    return dict(track_id=track_id,world_pose=pose,speed=float(speed),length=float(length),width=float(width))


def half_extent(entity, axis):
    rotation=entity['world_pose'][:2,:2]
    return abs(np.dot(axis,rotation[:,0]))*entity['length']*.5+abs(np.dot(axis,rotation[:,1]))*entity['width']*.5


def boxes_overlap(a,b):
    difference=b['world_pose'][:2,3]-a['world_pose'][:2,3]
    for rotation in [a['world_pose'][:2,:2],b['world_pose'][:2,:2]]:
        for axis in rotation.T:
            axis=axis/max(np.linalg.norm(axis),1e-9)
            if abs(np.dot(difference,axis))>=half_extent(a,axis)+half_extent(b,axis):
                return False
    return True


def simple_rule_step(state, path, surrounding, dt, config=SimpleRuleConfig()):
    """Read one shared snapshot, decide acceleration, then integrate one step."""
    if not np.isfinite(dt) or dt<=0: raise ValueError('Traffic step must be positive.')
    pose=state.world_pose(path)
    forward=pose[:2,0];left=pose[:2,1]
    leader=None
    gap=float('inf')
    for entity in surrounding:
        if entity['track_id']==state.track_id:continue
        difference=entity['world_pose'][:2,3]-pose[:2,3]
        longitudinal=float(np.dot(difference,forward))
        lateral=abs(float(np.dot(difference,left)))
        if longitudinal<=0 or np.dot(entity['world_pose'][:2,0],forward)<.5:continue
        if lateral>state.width*.5+half_extent(entity,left)+config.lane_margin:continue
        candidate=longitudinal-state.length*.5-half_extent(entity,forward)
        if candidate<gap:gap=candidate;leader=entity
    desired_gap=config.minimum_gap+state.speed*config.time_headway
    closing=0. if leader is None else state.speed-leader['speed']
    ttc=gap/closing if closing>1e-6 else float('inf')
    mode='cruise'
    target=state.target_speed
    if leader is not None and (gap<config.minimum_gap or ttc<config.emergency_ttc):
        acceleration=-config.emergency_braking;mode='emergency_brake'
    elif leader is not None and ((gap<desired_gap and state.speed>max(leader['speed']-1.,0.)) or ttc<config.caution_ttc):
        acceleration=-config.comfortable_braking;mode='yield_brake'
    else:
        if leader is not None and gap<desired_gap+3.:
            target=min(target,leader['speed']);mode='follow'
        acceleration=float(np.clip((target-state.speed),-config.comfortable_braking,config.maximum_acceleration))
    next_speed=max(0.,state.speed+acceleration*dt)
    distance=state.distance+.5*(state.speed+next_speed)*dt
    path.sample(distance)  # Fail explicitly instead of teleporting at path ends.
    result=replace(state,distance=distance,speed=next_speed)
    diagnostics=dict(mode=mode,acceleration=acceleration,leader_id=None if leader is None else leader['track_id'],
        gap_m=None if leader is None else gap,desired_gap_m=desired_gap,
        closing_speed_mps=closing,ttc_s=None if not np.isfinite(ttc) else ttc)
    return result,diagnostics


def verify_simple_rules():
    path=RoadPath([[0,0,0],[400,0,0]])
    initial=VehicleState(6,50.,16.,16.,4.5,1.9,.8)
    traces=[]
    for braking in [False,True]:
        state=initial;ego_s=80.;ego_speed=16.;rows=[]
        for k in range(160):
            t=k*.05
            pose=np.eye(4);pose[0,3]=ego_s
            entity=vehicle_entity(-1,pose,ego_speed,4.08,1.73,1.5)
            previous=state
            state,decision=simple_rule_step(state,path,[entity],.05)
            acceleration=-4. if braking and 1<=t<3 else 2. if braking and 3<=t<7 else 0.
            next_ego_speed=min(16.,max(0.,ego_speed+acceleration*.05))
            ego_s+=.5*(ego_speed+next_ego_speed)*.05;ego_speed=next_ego_speed
            actual=(state.speed-previous.speed)/.05
            assert -6.-1e-7<=actual<=1.5+1e-7 and state.speed>=0
            npc=vehicle_entity(6,state.world_pose(path),state.speed,state.length,state.width)
            ego_pose=np.eye(4);ego_pose[0,3]=ego_s
            ego=vehicle_entity(-1,ego_pose,ego_speed,4.08,1.73,1.5)
            assert not boxes_overlap(npc,ego),'Rule following produced an overlap in the controlled test.'
            rows.append(dict(time=t,speed=state.speed,**decision))
        traces.append(rows)
    assert all(row['mode']=='cruise' for row in traces[0])
    assert any(row['mode']=='yield_brake' for row in traces[1])
    brake_index=next(i for i,row in enumerate(traces[1]) if row['mode']=='yield_brake')
    assert any(row['acceleration']>0 for row in traces[1][brake_index+1:]),'No recovery after ego released the gap.'
    assert max(abs(a['speed']-b['speed']) for a,b in zip(*traces))>2.
    return dict(passed=True,maximum_counterfactual_speed_difference_mps=max(abs(a['speed']-b['speed']) for a,b in zip(*traces)))
