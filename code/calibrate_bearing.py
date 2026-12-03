import csv
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

output = Path.home() / "phase_5_robo_master/calibration/bearing_halfway.csv"
output.parent.mkdir(parents=True, exist_ok=True)

detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
    cv2.aruco.DetectorParameters()
)
rows = []
counts = {"images": 0, "incomplete": 0}
camera = {"info": None}

rclpy.init()
node = rclpy.create_node("phase5_bearing_calibration")

def on_info(msg):
    camera["info"] = msg

def on_image(msg):
    if len(rows) >= 200:
        return
    counts["images"] += 1
    info = camera["info"]
    if info is None or (msg.width, msg.height) != (info.width, info.height):
        return
    if msg.encoding not in ("bgr8", "rgb8"):
        return

    pixels = np.frombuffer(msg.data, dtype=np.uint8)
    image = pixels.reshape(msg.height, msg.step)[:, :msg.width * 3]
    image = image.reshape(msg.height, msg.width, 3)
    conversion = cv2.COLOR_BGR2GRAY if msg.encoding == "bgr8" else cv2.COLOR_RGB2GRAY
    gray = cv2.cvtColor(image, conversion)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None or not {1, 2, 3}.issubset(set(ids.flatten())):
        counts["incomplete"] += 1
        return

    centres = {
        int(tag_id): float(corner.reshape(4, 2)[:, 0].mean())
        for corner, tag_id in zip(corners, ids.flatten())
    }
    fx, cx = float(info.k[0]), float(info.k[2])
    if fx <= 0:
        return
    bearings = {i: math.atan2(cx - centres[i], fx) for i in (1, 2, 3)}
    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    rows.append([
        stamp, centres[1], centres[2], centres[3],
        bearings[1], bearings[2], bearings[3],
        bearings[2] - bearings[1], bearings[3] - bearings[1]
    ])

node.create_subscription(CameraInfo, "/camera/camera_info", on_info, 10)
node.create_subscription(Image, "/camera/image_color", on_image, qos_profile_sensor_data)

print("Collecting 200 frames with all three 36h11 tags. Keep robot stationary.", flush=True)
deadline = time.monotonic() + 90
try:
    while rclpy.ok() and len(rows) < 200 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
finally:
    node.destroy_node()
    rclpy.try_shutdown()

with output.open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["stamp_s", "u1_px", "u2_px", "u3_px",
                     "beta1_rad", "beta2_rad", "beta3_rad",
                     "z2_rad", "z3_rad"])
    writer.writerows(rows)

print(f"Complete frames: {len(rows)} / images received: {counts['images']}")
print(f"Frames missing at least one tag: {counts['incomplete']}")
print(f"Saved: {output}")
if len(rows) >= 2:
    sd2 = statistics.stdev(row[7] for row in rows)
    sd3 = statistics.stdev(row[8] for row in rows)
    fx = float(camera["info"].k[0])
    floor = math.sqrt(2) / fx
    sigma = max(sd2, sd3, floor)
    print(f"SD of beta2-beta1: {sd2:.6f} rad")
    print(f"SD of beta3-beta1: {sd3:.6f} rad")
    print(f"One-pixel noise floor: {floor:.6f} rad")
    print(f"Phase 5 sigma_rel: {sigma:.6f} rad")
    print(f"Phase 5 R: {sigma**2:.9f} rad^2")
