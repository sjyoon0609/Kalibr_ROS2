#!/usr/bin/env python3
"""Compare Kalibr's repeated, sorted samples to independent native CDR reads.

Verification fixtures here use packed mono8 and ordinary six-axis IMU; other
raw/compressed image encodings are covered separately in test_readers.py.
The stable digest per topic is SHA256 over concatenated records sorted by
(header_ns, input ordinal): signed little-endian int64 ns then the 32-byte
SHA256 of gray pixels or six little-endian float64s (omega then acceleration).
"""
import argparse
import csv
import hashlib
from pathlib import Path
import struct

import cv2
import numpy as np
import rosbag2_py as rb
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, Imu
from kalibr_common import BagImageDatasetReader, BagImuDatasetReader


def digest(samples):
    h = hashlib.sha256()
    for ns, payload_hash in samples:
        h.update(struct.pack("<q", ns))
        h.update(payload_hash)
    return h.hexdigest()


def asl_rows(sensor, is_image):
    with (sensor / "data.csv").open(newline="") as stream:
        for ts, *values in csv.reader(line for line in stream if not line.startswith("#")):
            if is_image:
                im = cv2.imread(str(sensor / "data" / values[0]), cv2.IMREAD_UNCHANGED)
                assert im is not None and im.ndim == 2 and im.dtype == np.uint8
                raw = im.tobytes()
            else:
                raw = struct.pack("<6d", *map(float, values))
            yield int(ts), hashlib.sha256(raw).digest()


def audit(bag, topic, is_image, sensor=None):
    reader = rb.SequentialReader()
    reader.open(rb.StorageOptions(uri=bag, storage_id="sqlite3"), rb.ConverterOptions("cdr", "cdr"))
    cls = Image if is_image else Imu
    expected_type = "sensor_msgs/msg/" + cls.__name__
    assert any(m.name == topic and m.type == expected_type and m.serialization_format == "cdr"
               for m in reader.get_all_topics_and_types()), topic
    reader.set_filter(rb.StorageFilter(topics=[topic]))
    samples, lag = [], []
    while reader.has_next():
        _, payload, record_ns = reader.read_next()
        m = deserialize_message(payload, cls)
        ns = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
        if is_image:
            assert m.encoding == "mono8" and m.step == m.width
            assert len(m.data) == m.width * m.height
            data = m.data
        else:
            w, a = m.angular_velocity, m.linear_acceleration
            data = struct.pack("<6d", w.x, w.y, w.z, a.x, a.y, a.z)
        samples.append((ns, hashlib.sha256(data).digest()))
        lag.append(record_ns - ns)
    assert samples
    stamp = np.array([s[0] for s in samples], dtype=np.int64)
    ds = (BagImageDatasetReader if is_image else BagImuDatasetReader)(bag, topic)
    ref = sorted(samples, key=lambda s: s[0])
    if sensor is not None:
        assert list(asl_rows(sensor, is_image)) == ref, f"source mismatch for {topic}"
    for _ in range(2):
        returned = []
        for t, *data in ds.readDataset():
            if is_image:
                im, = data
                assert im.ndim == 2 and im.dtype == np.uint8 and im.flags.c_contiguous
                raw = im.tobytes()
            else:
                w, a = data
                assert w.shape == a.shape == (3,) and np.isfinite(data).all()
                raw = struct.pack("<6d", *w, *a)
            returned.append((t.toNSec(), hashlib.sha256(raw).digest()))
        assert ref == returned, topic
    dt = np.diff(stamp)
    print(f"{topic}: n={len(ref)}, header=[{stamp.min()},{stamp.max()}], zero/dup/reversed="
          f"{(stamp == 0).sum()}/{len(stamp)-len(np.unique(stamp))}/{(dt < 0).sum()}, "
          f"dt_ms[p50,p95,max]={np.percentile(dt / 1e6, [50,95,100]) if dt.size else []}, "
          f"record-header_ms[min,max]=[{min(lag)/1e6},{max(lag)/1e6}], sha256={digest(ref)}")
    return stamp.min(), stamp.max()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bag")
    p.add_argument("--camera", default="/cam0/image_raw")
    p.add_argument("--imu")
    p.add_argument("--asl-mav0", type=Path, help="also check every sample against EuRoC cam0/imu0 PNG+CSV")
    args = p.parse_args()
    cam = audit(args.bag, args.camera, True, args.asl_mav0 / "cam0" if args.asl_mav0 else None)
    if args.imu:
        imu = audit(args.bag, args.imu, False, args.asl_mav0 / "imu0" if args.asl_mav0 else None)
        overlap = min(cam[1], imu[1]) - max(cam[0], imu[0])
        assert overlap > 0
        print(f"overlap_s={overlap/1e9}")
