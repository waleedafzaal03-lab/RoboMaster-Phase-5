"""Trial 01: drive half the initial ToF range after converting to camera origin.
Run only once following phase5_start_capture.py at the marked starting pose.
"""
import csv
import json
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Range

ROOT = Path.home() / 'phase_5_robo_master' / 'data' / 'trial02'
start_file = ROOT / 'start.json'
if not start_file.exists():
    raise SystemExit('Missing Trial 01 initial measurements')
if (ROOT / 'motion.json').exists() or (ROOT / 'motion.csv').exists():
    raise SystemExit('Trial 01 motion already saved; refusing to overwrite')
start = json.loads(start_file.read_text())
target = float(start['target_half_drive_m'])
if not (0.8 < target < 1.4):
    raise SystemExit(f'Unexpected half-distance target: {target:.3f} m')

def yaw(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))

def angle_difference(a, b):
    return math.atan2(math.sin(a-b), math.cos(a-b))

rclpy.init()
node = rclpy.create_node('phase5_trial02_halfway_drive')
publisher = node.create_publisher(Twist, '/cmd_vel', 10)
latest = {'odom':None, 'tof':None}
node.create_subscription(Odometry, '/odom', lambda m:latest.__setitem__('odom',(time.monotonic(),m)), qos_profile_sensor_data)
node.create_subscription(Range, '/range_0', lambda m:latest.__setitem__('tof',(time.monotonic(),float(m.range))), qos_profile_sensor_data)
rows=[]
reason='NOT_STARTED'
forward=0.0
lateral=0.0
heading_change=0.0
initial_tof=None
start_time=None
try:
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=0.1)
        if all(v is not None and time.monotonic()-v[0]<0.5 for v in latest.values()):
            break
    if not all(v is not None and time.monotonic()-v[0]<0.5 for v in latest.values()):
        raise RuntimeError('No fresh odometry and ToF; check Terminal 1 driver')
    initial_tof=latest['tof'][1]
    if not math.isfinite(initial_tof) or abs(initial_tof-start['range_raw_m'])>0.12:
        raise RuntimeError(f'Start ToF {initial_tof:.3f} m differs from saved {start["range_raw_m"]:.3f} m')
    pose=latest['odom'][1].pose.pose
    expected=start['odometry_start']
    position_shift=math.hypot(pose.position.x-expected['x_m'],pose.position.y-expected['y_m'])
    if position_shift>0.12 or abs(angle_difference(yaw(pose.orientation),expected['yaw_rad']))>0.18:
        raise RuntimeError(f'Robot moved since start capture: odometry shift {position_shift:.3f} m')
    x0,y0,h0=pose.position.x,pose.position.y,yaw(pose.orientation)
    print(f'Saved Dr={start["range_camera_m"]:.4f} m; target Dr/2={target:.4f} m; start ToF={initial_tof:.3f} m',flush=True)
    print('Movement enabled: driving forward now.',flush=True)
    start_time=time.monotonic()
    while True:
        rclpy.spin_once(node,timeout_sec=0.075)
        now=time.monotonic()
        if now-start_time>40:
            reason='TIMEOUT';break
        if latest['odom'] is None or now-latest['odom'][0]>0.6:
            reason='STALE_ODOM';break
        if latest['tof'] is None or now-latest['tof'][0]>0.8:
            reason='STALE_TOF';break
        if not math.isfinite(latest['tof'][1]) or latest['tof'][1]<0.70:
            reason='TOF_LIMIT';break
        pose=latest['odom'][1].pose.pose
        dx,dy=pose.position.x-x0,pose.position.y-y0
        forward=math.cos(h0)*dx+math.sin(h0)*dy
        lateral=-math.sin(h0)*dx+math.cos(h0)*dy
        heading_change=angle_difference(yaw(pose.orientation),h0)
        rows.append((now-start_time,forward,lateral,heading_change,latest['tof'][1]))
        if forward>=target:
            reason='TARGET_REACHED';break
        if forward < -0.05 or abs(lateral)>0.15 or abs(heading_change)>0.25:
            reason='PATH_DEVIATION';break
        command=Twist()
        command.linear.x=min(0.06,max(0.025,0.5*(target-forward)))
        publisher.publish(command)
finally:
    for _ in range(10):
        publisher.publish(Twist())
        rclpy.spin_once(node,timeout_sec=0.05)
    if rows:
        with (ROOT/'motion.csv').open('w',newline='') as file:
            writer=csv.writer(file)
            writer.writerow(('elapsed_s','forward_odom_m','lateral_odom_m','heading_change_rad','tof_m'))
            writer.writerows(rows)
        summary={'stop_reason':reason,'target_half_distance_m':target,'start_tof_m':initial_tof,
                 'odom_forward_m':forward,'odom_lateral_m':lateral,'heading_change_rad':heading_change,
                 'last_tof_m':rows[-1][-1],'elapsed_s':rows[-1][0]}
        (ROOT/'motion.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Stop: {reason}; odometry travel: {forward:.4f} m; lateral: {lateral:+.4f} m; heading: {math.degrees(heading_change):+.2f} deg',flush=True)
    print(f'Motion record: {ROOT/"motion.json"}',flush=True)
    node.destroy_node()
    rclpy.try_shutdown()
