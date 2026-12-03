"""Phase 5 Trial 03: capture 50 same-image relative bearings at halfway.
Robot stays stationary; this script creates no movement publisher.
"""
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Range

ROOT=Path.home()/'phase_5_robo_master/data/trial03'
if not (ROOT/'motion.json').exists() or not (ROOT/'start.json').exists():
    raise SystemExit('Missing start or motion record')
if (ROOT/'halfway_bearings.csv').exists():
    raise SystemExit('Halfway data already exist; existing files preserved')
motion=json.loads((ROOT/'motion.json').read_text())
if motion.get('stop_reason')!='TARGET_REACHED':
    raise SystemExit('Trial did not reach halfway target')

parameters=cv2.aruco.DetectorParameters()
parameters.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
detector=cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),parameters)
rclpy.init()
node=rclpy.create_node('phase5_trial03_halfway_capture')
state={'info':None,'frames':[],'ranges':[],'images':0,'missing':0}

def on_info(msg):
    state['info']=msg

def on_range(msg):
    if len(state['ranges'])<30 and math.isfinite(msg.range) and msg.min_range<=msg.range<=msg.max_range:
        state['ranges'].append((msg.header.stamp.sec+1e-9*msg.header.stamp.nanosec,float(msg.range)))

def on_image(msg):
    if len(state['frames'])>=50:
        return
    state['images']+=1
    info=state['info']
    if info is None or (info.width,info.height)!=(msg.width,msg.height) or msg.encoding not in ('bgr8','rgb8'):
        return
    data=np.frombuffer(msg.data,dtype=np.uint8)
    if len(data)!=msg.height*msg.step:
        return
    image=data.reshape(msg.height,msg.step)[:,:msg.width*3].reshape(msg.height,msg.width,3)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY if msg.encoding=='bgr8' else cv2.COLOR_RGB2GRAY)
    corners,ids,_=detector.detectMarkers(gray)
    if ids is None or not {1,2,3}.issubset(set(map(int,ids.flatten()))):
        state['missing']+=1
        return
    u={int(i):float(c.reshape(4,2)[:,0].mean()) for c,i in zip(corners,ids.flatten())}
    fx,cx=float(info.k[0]),float(info.k[2])
    if fx<=0:
        return
    b={i:math.atan2(cx-u[i],fx) for i in (1,2,3)}
    stamp=msg.header.stamp.sec+1e-9*msg.header.stamp.nanosec
    state['frames'].append((stamp,u[1],u[2],u[3],b[1],b[2],b[3],b[2]-b[1],b[3]-b[1]))

node.create_subscription(CameraInfo,'/camera/camera_info',on_info,10)
node.create_subscription(Image,'/camera/image_color',on_image,qos_profile_sensor_data)
node.create_subscription(Range,'/range_0',on_range,qos_profile_sensor_data)
print('Trial 03 halfway: collecting 50 full tag frames, robot stationary.',flush=True)
end=time.monotonic()+70
try:
    while rclpy.ok() and time.monotonic()<end and (len(state['frames'])<50 or len(state['ranges'])<30):
        rclpy.spin_once(node,timeout_sec=0.1)
finally:
    node.destroy_node();rclpy.try_shutdown()
print(f"Complete frames: {len(state['frames'])}/50; images: {state['images']}; incomplete frames: {state['missing']}")
print(f"ToF readings: {len(state['ranges'])}/30")
if len(state['frames'])<50 or len(state['ranges'])<30:
    raise SystemExit('Incomplete capture; no halfway files saved')
with (ROOT/'halfway_bearings.csv').open('w',newline='') as file:
    w=csv.writer(file)
    w.writerow(('stamp_s','u1_px','u2_px','u3_px','beta1_rad','beta2_rad','beta3_rad','z2_rad','z3_rad'))
    w.writerows(state['frames'])
with (ROOT/'halfway_range.csv').open('w',newline='') as file:
    w=csv.writer(file);w.writerow(('stamp_s','tof_range_m'));w.writerows(state['ranges'])
avg=float(np.mean([r for _,r in state['ranges']]))
summary={'full_tag_frames':len(state['frames']),'mean_halfway_tof_m':avg,
         'odometry_forward_m':motion['odom_forward_m'],
         'odometry_lateral_m':motion['odom_lateral_m'],
         'heading_change_rad':motion['heading_change_rad']}
(ROOT/'halfway.json').write_text(json.dumps(summary,indent=2)+'\n')
print(f'Mean halfway ToF: {avg:.4f} m; saved: {ROOT/"halfway_bearings.csv"}')
