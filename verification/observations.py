#!/usr/bin/env python3
"""Fingerprint detected cam0 corner IDs by header timestamp before optimization."""
import argparse
import hashlib
import struct
import numpy as np
import aslam_cv_backend as acvb
import kalibr_common as kc
import kalibr_camera_calibration as kcc
from kalibr_imu_camera_calibration import IccSensors

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("bag")
p.add_argument("target")
p.add_argument("--cams", help="use production IMU/cam detector with these calibrated intrinsics")
args = p.parse_args()
target = kc.CalibrationTargetParameters(args.target)
data = kc.BagImageDatasetReader(args.bag, "/cam0/image_raw")
if args.cams:
    cfg = kc.CameraChainParameters(args.cams).getCameraParameters(0)
    obs = IccSensors.IccCamera(cfg, target, data, showCorners=False, showReproj=False).targetObservations
else:
    detector = kcc.CameraGeometry(acvb.DistortedPinhole, target, data).ctarget.detector
    obs = kc.extractCornersFromDataset(data, detector, multithreading=False, clearImages=True,
                                       noTransformation=True)
h = hashlib.sha256()
counts = []
coords = []
for o in sorted(obs, key=lambda x: x.time().toNSec()):
    ids = np.asarray(o.getCornersIdx(), dtype="<i4").reshape(-1)
    uv = np.asarray(o.getCornersImageFrame())
    assert uv.shape == (len(ids), 2) and len(ids) == len(np.unique(ids)) and np.isfinite(uv).all()
    h.update(struct.pack("<qI", o.time().toNSec(), len(ids)))
    h.update(np.sort(ids).tobytes())
    counts.append(len(ids))
    coords.append(uv)
coords = np.vstack(coords)
print(f"frames={len(obs)}/{data.numImages()} corners={sum(counts)} "
      f"bounds_px={coords.min(axis=0).tolist()}..{coords.max(axis=0).tolist()} "
      f"header_corner_ids_sha256={h.hexdigest()}")
