"""User-editable scripted car scenarios: spawn once, then brake or change lane."""
import numpy as np

from traffic import yaw_rotation


class ScriptedCar:
    def __init__(self, config, road, ego_start_distance, ego_start_speed, actor_metadata, source_pose, ego_start_z):
        self.config=config
        self.road=road
        self.track_id=int(config.get('asset_track_id',6))
        spawn=config['spawn']
        self.initial_distance=float(ego_start_distance)+float(spawn['forward_m'])
        self.initial_left=float(spawn.get('left_m',0))
        initial_speed=spawn.get('speed_mps','ego')
        self.initial_speed=float(ego_start_speed if initial_speed=='ego' else initial_speed)
        if self.initial_speed<0 or not np.isfinite([self.initial_distance,self.initial_left,self.initial_speed]).all():
            raise ValueError('Spawn must be finite and speed nonnegative.')
        self.length=float(actor_metadata['length']);self.width=float(actor_metadata['width'])
        self.height=float(actor_metadata['height'])
        self.center_height=float(source_pose[2,3]-ego_start_z)
        yaw=float(np.arctan2(source_pose[1,0],source_pose[0,0]))
        self.tilt=yaw_rotation(-yaw) @ source_pose[:3,:3]
        self.events=sorted(config.get('events',[]),key=lambda value:float(value['start_s']))
        self.longitudinal=[];self.lateral=[]
        for event in self.events:
            start=float(event['start_s']);duration=float(event['duration_s'])
            if not np.isfinite([start,duration]).all() or start<0 or duration<=0:
                raise ValueError('Event start must be nonnegative and duration positive.')
            if event['type'] in ['brake','accelerate']:
                acceleration=float(event['acceleration_mps2'])
                if not np.isfinite(acceleration) or (event['type']=='brake' and acceleration>=0) or (event['type']=='accelerate' and acceleration<=0):
                    raise ValueError('Brake must have negative acceleration; accelerate must be positive.')
                collection=self.longitudinal
            elif event['type']=='lane_change':
                if not np.isfinite(float(event['target_left_m'])):raise ValueError('Lane target must be finite.')
                collection=self.lateral
            else:raise ValueError(f'Unknown scenario event: {event["type"]}')
            if collection and start<float(collection[-1]['start_s'])+float(collection[-1]['duration_s']):
                raise ValueError('Events on the same control axis must not overlap.')
            collection.append(event)

    def longitudinal_at(self,time):
        t=float(time)
        if t<0:return self.initial_distance+self.initial_speed*t,self.initial_speed,0.
        stops=sorted({0.,t,*[float(e['start_s']) for e in self.longitudinal if 0<float(e['start_s'])<t],
                      *[float(e['start_s'])+float(e['duration_s']) for e in self.longitudinal if 0<float(e['start_s'])+float(e['duration_s'])<t]})
        distance=self.initial_distance;speed=self.initial_speed
        for a,b in zip(stops,stops[1:]):
            mid=(a+b)*.5;acc=0.
            for event in self.longitudinal:
                if float(event['start_s'])<=mid<float(event['start_s'])+float(event['duration_s']):acc=float(event['acceleration_mps2'])
            dt=b-a
            if acc<0 and speed+acc*dt<0:
                distance+=speed*speed/(-2*acc);speed=0.
            else:
                distance+=speed*dt+.5*acc*dt*dt;speed=max(0.,speed+acc*dt)
        acceleration=0.
        for event in self.longitudinal:
            if float(event['start_s'])<=t<float(event['start_s'])+float(event['duration_s']):acceleration=float(event['acceleration_mps2'])
        return distance,speed,acceleration

    def lateral_at(self,time):
        left=self.initial_left
        for event in self.lateral:
            start=float(event['start_s']);duration=float(event['duration_s']);target=float(event['target_left_m'])
            if time<start:return left,0.,0.
            if time>=start+duration:left=target;continue
            u=(time-start)/duration;delta=target-left
            value=10*u**3-15*u**4+6*u**5
            rate=(30*u**2-60*u**3+30*u**4)/duration
            acceleration=(60*u-180*u**2+120*u**3)/(duration*duration)
            return left+delta*value,delta*rate,delta*acceleration
        return left,0.,0.

    def at(self,time):
        distance,speed,acceleration=self.longitudinal_at(time)
        left,lateral_speed,lateral_acceleration=self.lateral_at(time)
        point,heading=self.road.sample(distance)
        forward=np.array([np.cos(heading),np.sin(heading),0.])
        normal=np.array([-np.sin(heading),np.cos(heading),0.])
        yaw=heading+np.arctan2(lateral_speed,max(speed,.1))
        pose=np.eye(4);pose[:3,:3]=yaw_rotation(yaw) @ self.tilt
        pose[:3,3]=point+normal*left+[0,0,self.center_height]
        velocity=forward*speed+normal*lateral_speed
        mode='lane_change' if abs(lateral_speed)>.001 else 'brake' if acceleration<0 else 'accelerate' if acceleration>0 else 'cruise'
        override=dict(track_id=self.track_id,world_pose=pose.tolist(),velocity_world=velocity.tolist())
        if self.config.get('appearance'):override['appearance']=self.config['appearance']
        return dict(time_s=float(time),distance=distance,speed=speed,left_m=left,lateral_speed=lateral_speed,
                    lateral_acceleration=lateral_acceleration,acceleration=acceleration,mode=mode,
                    world_pose=pose,override=override)


def verify_scenarios():
    from traffic import RoadPath
    road=RoadPath([[0,0,0],[500,0,0]])
    meta=dict(length=4.3,width=2.,height=1.9)
    source=np.eye(4);source[2,3]=.95
    config=dict(spawn=dict(forward_m=28,left_m=3.5,speed_mps=16),events=[
        dict(type='brake',start_s=1,duration_s=2,acceleration_mps2=-4),
        dict(type='lane_change',start_s=1,duration_s=2.5,target_left_m=0)])
    car=ScriptedCar(config,road,50,16,meta,source,0)
    assert abs(car.at(0)['distance']-78)<1e-10 and car.at(0)['left_m']==3.5
    assert abs(car.at(3)['speed']-8)<1e-10 and car.at(3.5)['left_m']==0
    assert car.at(.99)['lateral_speed']==0 and abs(car.at(3.5)['lateral_speed'])<1e-10
    states=[car.at(t) for t in np.linspace(0,4,161)]
    assert all(s['speed']>=0 for s in states)
    assert all(a['left_m']>=b['left_m'] for a,b in zip(states,states[1:]))
    # Moving ego after initialization must not drag the scripted actor with it.
    assert abs(car.at(2)['distance']-108)<1e-10
    stop=ScriptedCar(dict(spawn=dict(forward_m=28,speed_mps=2),events=[dict(type='brake',start_s=0,duration_s=2,acceleration_mps2=-4)]),road,50,16,meta,source,0)
    assert stop.at(2)['speed']==0 and abs(stop.at(2)['distance']-78.5)<1e-10
    return dict(passed=True,cutin_start_left=3.5,cutin_end_left=0.,brake_end_speed=8.,no_negative_speed=True)
