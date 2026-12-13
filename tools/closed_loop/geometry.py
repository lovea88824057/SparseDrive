"""Coordinate conversion and a trajectory-following bicycle controller."""
import numpy as np


def make_ego_from_lidar(forward=0.0, height=1.84023):
    """A configurable virtual sensor, with x right, y forward and z up."""
    if not np.isfinite([forward, height]).all() or forward < 0:
        raise ValueError("Virtual LiDAR forward offset must be finite and nonnegative.")
    return np.array([[0, 1, 0, forward], [-1, 0, 0, 0],
                     [0, 0, 1, height], [0, 0, 0, 1.]], dtype=np.float64)


def sensor_trajectory_to_ego(trajectory, ego_from_lidar=None, sample_dt=0.5,
                             future_yaw=None, return_yaw=False):
    """Recover the planar vehicle reference from a rigid sensor's position path.

    With a sensor ahead of the nonholonomic control point, its path tangent is
    not the vehicle heading. Infer heading using q_dot dot n(theta) = a*theta_dot,
    with a the forward lever arm. Cubic Hermite interpolation and RK4 integrate
    this relation from the known current heading. Supplied future headings avoid
    this inference when a policy actually predicts them. Only upright, canonical
    virtual LiDAR axes are supported; road roll/pitch remain a planar assumption.
    """
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.ndim != 2 or trajectory.shape[1] != 2 or len(trajectory) < 2 or not np.isfinite(trajectory).all():
        raise ValueError("Expected finite sensor waypoints with shape (N, 2).")
    if not np.isfinite(sample_dt) or sample_dt <= 0:
        raise ValueError("Waypoint interval must be positive.")
    transform = make_ego_from_lidar() if ego_from_lidar is None else np.asarray(ego_from_lidar, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Expected a finite 4x4 sensor-to-ego transform.")
    canonical = make_ego_from_lidar()
    if not np.allclose(transform[:3, :3], canonical[:3, :3], atol=1e-8) or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError("This controller supports canonical upright virtual LiDAR axes.")
    offset = transform[:2, 3]
    if offset[0] < 0 or abs(offset[1]) > 1e-8:
        raise ValueError("This controller supports a nonnegative forward sensor offset.")
    sensor_path = trajectory @ transform[:2, :2].T + offset
    if future_yaw is not None:
        yaw = np.asarray(future_yaw, dtype=np.float64)
        if yaw.shape != (len(trajectory),) or not np.isfinite(yaw).all():
            raise ValueError("Expected one finite future vehicle heading per waypoint.")
    elif offset[0] == 0:
        tangent = np.gradient(np.vstack([offset, sensor_path]), sample_dt, axis=0, edge_order=2)[1:]
        yaw = np.arctan2(tangent[:, 1], tangent[:, 0])
    else:
        points = np.vstack([offset, sensor_path])
        velocity = np.gradient(points, sample_dt, axis=0, edge_order=2)
        yaw = np.empty(len(trajectory))
        heading = 0.0
        for i in range(len(trajectory)):
            def derivative(fraction, angle):
                s = fraction
                tangent = ((6*s*s-6*s) * points[i] / sample_dt
                           + (3*s*s-4*s+1) * velocity[i]
                           + (-6*s*s+6*s) * points[i+1] / sample_dt
                           + (3*s*s-2*s) * velocity[i+1])
                return (-np.sin(angle)*tangent[0] + np.cos(angle)*tangent[1]) / offset[0]

            estimated_distance = max(np.linalg.norm(points[i+1]-points[i]),
                                     sample_dt*np.linalg.norm(velocity[i]),
                                     sample_dt*np.linalg.norm(velocity[i+1]))
            subdivisions = max(16, int(np.ceil(estimated_distance / offset[0] * 8)))
            if subdivisions > 100000:
                raise ValueError("Sensor offset too small for a stable heading reconstruction.")
            h = sample_dt / subdivisions
            for k in range(subdivisions):
                s = k / subdivisions
                k1 = derivative(s, heading)
                k2 = derivative(s + .5/subdivisions, heading + .5*h*k1)
                k3 = derivative(s + .5/subdivisions, heading + .5*h*k2)
                k4 = derivative(s + 1/subdivisions, heading + h*k3)
                heading += h * (k1 + 2*k2 + 2*k3 + k4) / 6
            yaw[i] = heading
    rotated_offset = np.column_stack([np.cos(yaw)*offset[0]-np.sin(yaw)*offset[1],
                                      np.sin(yaw)*offset[0]+np.cos(yaw)*offset[1]])
    ego_path = sensor_path - rotated_offset
    return (ego_path, yaw) if return_yaw else ego_path


def trajectory_to_world(trajectory, world_from_lidar):
    points = np.column_stack([trajectory, np.zeros(len(trajectory)), np.ones(len(trajectory))])
    return (points @ world_from_lidar.T)[:, :3]


def advance_ego(pose, speed, trajectory, dt, wheelbase=2.8, ego_from_lidar=None, return_trace=False):
    """Track the next plan using pure pursuit, acceleration limits and 50 ms steps."""
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.shape != (6, 2) or not np.isfinite(trajectory).all():
        raise ValueError("Expected a finite (6, 2) trajectory in LiDAR coordinates.")
    if dt <= 0:
        raise ValueError("Simulation time must increase.")
    # Freeze the planned path in the initial vehicle frame, then recompute a
    # speed-dependent lookahead relative to the moving ego every substep.
    vehicle_trajectory = sensor_trajectory_to_ego(trajectory, ego_from_lidar)
    path = np.vstack([np.zeros(2), vehicle_trajectory])
    segments = np.diff(path, axis=0)
    segment_length = np.linalg.norm(segments, axis=1)
    arc_length = np.r_[0, np.cumsum(segment_length)]
    desired_speed = float(np.linalg.norm(vehicle_trajectory[0]) / 0.5)
    acceleration = float(np.clip((desired_speed - speed) / dt, -4.0, 2.0))
    yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
    initial_yaw = yaw
    result = pose.copy()
    local_position = np.zeros(2)
    steering = 0.0
    trace = []
    substeps = max(1, int(np.ceil(dt / 0.05)))
    sub_dt = dt / substeps
    for _ in range(substeps):
        fraction = np.clip(
            np.sum((local_position - path[:-1]) * segments, axis=1) /
            np.maximum(segment_length ** 2, 1e-8), 0, 1,
        )
        closest = path[:-1] + fraction[:, None] * segments
        nearest = int(np.argmin(np.sum((closest - local_position) ** 2, axis=1)))
        progress = arc_length[nearest] + fraction[nearest] * segment_length[nearest]
        target_distance = min(progress + max(3.0, speed * 0.8), arc_length[-1])
        target = np.array([np.interp(target_distance, arc_length, path[:, axis]) for axis in range(2)])
        relative = target - local_position
        local_yaw = yaw - initial_yaw
        target_forward = np.cos(local_yaw) * relative[0] + np.sin(local_yaw) * relative[1]
        target_left = -np.sin(local_yaw) * relative[0] + np.cos(local_yaw) * relative[1]
        steering = 0.0
        if target_forward > 0.1:
            distance2 = max(float(relative @ relative), 1.0)
            steering = float(np.clip(np.arctan(wheelbase * 2 * target_left / distance2), -0.45, 0.45))
        next_speed = max(0.0, speed + acceleration * sub_dt)
        mean_speed = (speed + next_speed) * 0.5
        yaw_delta = mean_speed * np.tan(steering) / wheelbase * sub_dt
        heading = yaw + yaw_delta * 0.5
        result[:2, 3] += mean_speed * sub_dt * np.array([np.cos(heading), np.sin(heading)])
        local_heading = heading - initial_yaw
        local_position += mean_speed * sub_dt * np.array([np.cos(local_heading), np.sin(local_heading)])
        yaw += yaw_delta
        speed = next_speed
        if return_trace:
            turn = yaw-initial_yaw
            rotation = np.array([[np.cos(turn), -np.sin(turn), 0],
                                 [np.sin(turn), np.cos(turn), 0], [0,0,1]])
            trace_pose = result.copy()
            trace_pose[:3,:3] = rotation @ pose[:3,:3]
            trace.append(dict(time_s=(_+1)*sub_dt, pose=trace_pose.tolist(), speed_mps=speed))
    turn = yaw - initial_yaw
    rotation = np.array([[np.cos(turn), -np.sin(turn), 0],
                         [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    result[:3, :3] = rotation @ pose[:3, :3]
    control = {"steering_rad": steering, "acceleration_mps2": acceleration,
               "desired_speed_mps": desired_speed}
    if return_trace:
        control['substeps'] = trace
    return result, speed, control
