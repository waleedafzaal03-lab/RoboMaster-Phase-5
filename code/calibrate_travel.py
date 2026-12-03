import csv
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Range
from rclpy.qos import qos_profile_sensor_data

def yaw(q):
    return math.atan2(
        2 * (q.w * q.z + q.x * q.y),
        1 - 2 * (q.y * q.y + q.z * q.z)
    )

rclpy.init()
node = rclpy.create_node("phase5_calibration_drive3")
publisher = node.create_publisher(Twist, "/cmd_vel", 10)
latest = {"odom": None, "tof": None}

node.create_subscription(
    Odometry, "/odom",
    lambda msg: latest.__setitem__("odom", (time.monotonic(), msg)),
    qos_profile_sensor_data
)
node.create_subscription(
    Range, "/range_0",
    lambda msg: latest.__setitem__("tof", (time.monotonic(), float(msg.range))),
    qos_profile_sensor_data
)

output = Path.home() / "phase_5_robo_master/calibration/travel_run3.csv"
output.parent.mkdir(parents=True, exist_ok=True)
rows = []
reason = "NOT_STARTED"
travel = 0.0

try:
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline and (
        latest["odom"] is None or latest["tof"] is None
    ):
        rclpy.spin_once(node, timeout_sec=0.1)

    if latest["odom"] is None or latest["tof"] is None:
        raise RuntimeError("Missing odometry or ToF before movement")
    if not 1.5 < latest["tof"][1] < 3.0:
        raise RuntimeError(f"Unexpected start ToF: {latest['tof'][1]:.3f} m")

    pose = latest["odom"][1].pose.pose
    x0, y0, heading0 = (
        pose.position.x, pose.position.y, yaw(pose.orientation)
    )
    print(
        f"Start ToF: {latest['tof'][1]:.3f} m; "
        "target odometry travel: 1.10 m. Moving now.",
        flush=True
    )
    start = time.monotonic()

    while True:
        rclpy.spin_once(node, timeout_sec=0.08)
        now = time.monotonic()

        if now - start > 35:
            reason = "TIMEOUT"
            break
        if latest["odom"] is None or now - latest["odom"][0] > 0.6:
            reason = "STALE_ODOM"
            break
        if latest["tof"] is None or now - latest["tof"][0] > 0.8:
            reason = "STALE_TOF"
            break
        if not math.isfinite(latest["tof"][1]) or latest["tof"][1] < 0.70:
            reason = "TOF_LIMIT"
            break

        pose = latest["odom"][1].pose.pose
        dx = pose.position.x - x0
        dy = pose.position.y - y0
        travel = math.cos(heading0) * dx + math.sin(heading0) * dy
        lateral = -math.sin(heading0) * dx + math.cos(heading0) * dy
        heading = math.atan2(
            math.sin(yaw(pose.orientation) - heading0),
            math.cos(yaw(pose.orientation) - heading0)
        )
        rows.append((now - start, travel, lateral, heading, latest["tof"][1]))

        if travel >= 1.10:
            reason = "TARGET_REACHED"
            break
        if travel < -0.05 or abs(lateral) > 0.20 or abs(heading) > 0.35:
            reason = "PATH_DEVIATION"
            break

        command = Twist()
        command.linear.x = min(0.06, max(0.025, 0.5 * (1.10 - travel)))
        publisher.publish(command)

finally:
    for _ in range(10):
        publisher.publish(Twist())
        rclpy.spin_once(node, timeout_sec=0.05)

    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "elapsed_s", "forward_odom_m", "lateral_odom_m",
            "heading_change_rad", "tof_m"
        ])
        writer.writerows(rows)

    print(
        f"Stop: {reason}; odometry forward travel: {travel:.3f} m; "
        f"saved: {output}",
        flush=True
    )
    node.destroy_node()
    rclpy.try_shutdown()
