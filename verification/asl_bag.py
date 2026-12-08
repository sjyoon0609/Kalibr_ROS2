#!/usr/bin/env python3
"""Write a native Humble sqlite3/CDR bag from EuRoC ASL PNGs and CSVs.

    source /opt/ros/humble/setup.bash
    python3 verification/asl_bag.py cam_april/mav0 cam_bag --sensors cam0 cam1
    python3 verification/asl_bag.py imu_april/mav0 imu_bag

The CSVs specify the exact subset. Nothing is re-timed or resampled; record
and header stamps both use the original integer nanoseconds. Topics are
/cam0/image_raw, /cam1/image_raw, and /imu0. The output must not yet exist.
"""
import argparse
from array import array
import csv
import heapq
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def records(mav0, sensor):
    """Keep only one pending CSV row per stream, without loading its image."""
    path = mav0 / sensor / "data.csv"
    previous = None
    with path.open(newline="") as stream:
        for line_num, row in enumerate(csv.reader(stream), 1):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != (7 if sensor == "imu0" else 2):
                raise ValueError(f"{path}:{line_num}: unexpected column count")
            stamp = int(row[0])
            if previous is not None and stamp <= previous:
                raise ValueError(f"{path}:{line_num}: non-increasing timestamp")
            previous = stamp
            yield stamp, sensor, row[1:]
    if previous is None:
        raise ValueError(f"{path}: no measurements")


def convert(mav0, output, sensors):
    import cv2
    import numpy as np
    from rclpy.serialization import serialize_message
    import rosbag2_py as bag
    from sensor_msgs.msg import Image, Imu

    topics = {s: ("/imu0" if s == "imu0" else f"/{s}/image_raw") for s in sensors}
    counts = dict.fromkeys(sensors, 0)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / output.name
        writer = bag.SequentialWriter()
        try:
            writer.open(bag.StorageOptions(uri=str(staging), storage_id="sqlite3"),
                        bag.ConverterOptions("cdr", "cdr"))
            for sensor, topic in topics.items():
                typename = "Imu" if sensor == "imu0" else "Image"
                writer.create_topic(bag.TopicMetadata(
                    name=topic, type=f"sensor_msgs/msg/{typename}", serialization_format="cdr"))
            for stamp, sensor, values in heapq.merge(*(records(mav0, s) for s in sensors)):
                if sensor == "imu0":
                    measured = tuple(map(float, values))
                    if not all(map(math.isfinite, measured)):
                        raise ValueError(f"{sensor}:{stamp}: non-finite measurement")
                    msg = Imu()
                    msg.orientation_covariance[0] = -1.0  # no orientation in ASL
                    msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = measured[:3]
                    msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = measured[3:]
                else:
                    name, = values
                    if Path(name).name != name or not name.lower().endswith(".png"):
                        raise ValueError(f"{sensor}:{stamp}: expected PNG filename, got {name!r}")
                    path = mav0 / sensor / "data" / name
                    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                    if pixels is None or pixels.ndim != 2 or pixels.dtype != np.uint8:
                        raise ValueError(f"{path}: expected a readable mono8 PNG")
                    msg = Image()
                    msg.height, msg.width = pixels.shape
                    msg.step, msg.encoding = msg.width, "mono8"
                    msg.data = array("B", pixels.tobytes())
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
                msg.header.frame_id = sensor
                writer.write(topics[sensor], serialize_message(msg), stamp)
                counts[sensor] += 1
        finally:
            # Humble flushes metadata when its SequentialWriter is released.
            del writer
        staging.rename(output)
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mav0", type=Path, help="directory containing cam0/, cam1/ and/or imu0/")
    ap.add_argument("output", type=Path, help="new ROS 2 bag directory")
    ap.add_argument("--sensors", nargs="+", choices=("cam0", "cam1", "imu0"),
                    default=("cam0", "cam1", "imu0"))
    args = ap.parse_args()
    if len(set(args.sensors)) != len(args.sensors):
        ap.error("each sensor may only be selected once")
    print(f"{args.output}: {convert(args.mav0, args.output, args.sensors)}")
