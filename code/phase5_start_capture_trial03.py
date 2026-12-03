"""Phase 5 trial 01: stationary initial ToF, odometry and 36h11 bearings.
No cmd_vel publisher is created. Camera frame is +x forward, +y left.
"""
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Range

ROOT = Path.home() / 'phase_5_robo_master' / 'data' / 'trial03'
DX_CAMERA_TO_TOF_M = 0.1375  # approximate tape measurement, ToF ahead
TARGET_FRAMES = 50
TARGET_RANGES = 50
if (ROOT/'start.json').exists():
    raise SystemExit('Trial 03 start already exists; existing data preserved.')

def yaw(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
parameters = cv2.aruco.DetectorParameters()
parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

rclpy.init()
node = rclpy.create_node('phase5_trial03_start_capture')
state = {'info':None, 'odom':None, 'odom_at_first_frame':None,
         'ranges':[], 'frames':[], 'received':0, 'missing':0}

def on_info(msg):
    state['info'] = msg

def on_odom(msg):
    state['odom'] = (time.monotonic(), msg)

def on_range(msg):
    if len(state['ranges']) < TARGET_RANGES and math.isfinite(msg.range) and msg.min_range <= msg.range <= msg.max_range:
        state['ranges'].append((msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,float(msg.range)))

def on_image(msg):
    if len(state['frames']) >= TARGET_FRAMES:
        return
    state['received'] += 1
    info = state['info']
    if info is None or (info.width,info.height) != (msg.width,msg.height) or msg.encoding not in ('bgr8','rgb8'):
        return
    data=np.frombuffer(msg.data,dtype=np.uint8)
    if len(data) != msg.height*msg.step:
        return
    pixels=data.reshape(msg.height,msg.step)[:,:msg.width*3].reshape(msg.height,msg.width,3)
    gray=cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY if msg.encoding=='bgr8' else cv2.COLOR_RGB2GRAY)
    corners,ids,_=detector.detectMarkers(gray)
    if ids is None or not {1,2,3}.issubset(set(map(int,ids.flatten()))):
        state['missing'] += 1
        return
    columns={int(i):float(c.reshape(4,2)[:,0].mean()) for c,i in zip(corners,ids.flatten())}
    fx,cx=float(info.k[0]),float(info.k[2])
    if fx<=0:
        return
    beta={i:math.atan2(cx-columns[i],fx) for i in (1,2,3)}
    stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
    state['frames'].append((stamp,columns[1],columns[2],columns[3],beta[1],beta[2],beta[3],beta[2]-beta[1],beta[3]-beta[1]))
    if state['odom_at_first_frame'] is None and state['odom'] is not None:
        state['odom_at_first_frame']=state['odom']

node.create_subscription(CameraInfo,'/camera/camera_info',on_info,10)
node.create_subscription(Image,'/camera/image_color',on_image,qos_profile_sensor_data)
node.create_subscription(Odometry,'/odom',on_odom,qos_profile_sensor_data)
node.create_subscription(Range,'/range_0',on_range,qos_profile_sensor_data)
print('Trial 03 start capture: robot MUST remain stationary. Waiting for 50 full frames and 50 ranges.',flush=True)
end=time.monotonic()+70
try:
    while rclpy.ok() and time.monotonic()<end and (len(state['frames'])<TARGET_FRAMES or len(state['ranges'])<TARGET_RANGES):
        rclpy.spin_once(node,timeout_sec=0.1)
finally:
    node.destroy_node()
    rclpy.try_shutdown()

print(f"Complete tag frames: {len(state['frames'])}/50; images received: {state['received']}; missing tag: {state['missing']}")
print(f"Valid ToF readings: {len(state['ranges'])}/50")
if len(state['frames'])<TARGET_FRAMES or len(state['ranges'])<TARGET_RANGES or state['odom_at_first_frame'] is None:
    raise SystemExit('Incomplete capture: no trial start files were saved. Check driver and marker view.')
ROOT.mkdir(parents=True,exist_ok=True)
with (ROOT/'start_bearings.csv').open('w',newline='') as file:
    w=csv.writer(file);w.writerow(('stamp_s','u1_px','u2_px','u3_px','beta1_rad','beta2_rad','beta3_rad','z2_rad','z3_rad'));w.writerows(state['frames'])
with (ROOT/'start_range.csv').open('w',newline='') as file:
    w=csv.writer(file);w.writerow(('stamp_s','tof_range_m'));w.writerows(state['ranges'])
odom=state['odom_at_first_frame'][1].pose.pose
r=float(np.mean([v for _,v in state['ranges']]))
start={'date_local':datetime.now().isoformat(timespec='seconds'),
       'range_raw_m':r,'camera_to_tof_forward_m':DX_CAMERA_TO_TOF_M,
       'range_camera_m':r+DX_CAMERA_TO_TOF_M,'target_half_drive_m':(r+DX_CAMERA_TO_TOF_M)/2,
       'sigma_range_m':0.05*r,'sigma_travel_m':0.0125,'sigma_relative_bearing_rad':0.002250,
       'odometry_start':{'x_m':odom.position.x,'y_m':odom.position.y,'yaw_rad':yaw(odom.orientation)},
       'image':{'width':state['info'].width,'height':state['info'].height,'fx_px':state['info'].k[0],'cx_px':state['info'].k[2]},
       'tag_family':'DICT_APRILTAG_36h11','full_tag_frames':len(state['frames'])}
(ROOT/'start.json').write_text(json.dumps(start,indent=2)+'\n')
print(f"Mean initial ToF: {r:.4f} m; camera-referenced D_r: {start['range_camera_m']:.4f} m")
print(f"Half-distance target: {start['target_half_drive_m']:.4f} m; sigma_r: {start['sigma_range_m']:.4f} m")
print(f"Saved: {ROOT/'start.json'} and two CSV files")
