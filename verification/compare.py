#!/usr/bin/env python3
"""Print cam0 estimate-minus-reference differences. Does not assume shared inputs."""
import argparse
from pathlib import Path

import numpy as np
import yaml


def cam(path):
    with path.open() as f:
        return yaml.safe_load(f)["cam0"]


def load_transform(c):
    t = np.asarray(c["T_cam_imu"], dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or abs(np.linalg.det(t[:3, :3]) - 1) > 1e-6):
        raise ValueError("Invalid rigid T_cam_imu")
    return t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("estimate", type=Path)
    args = p.parse_args()
    a, b = cam(args.reference), cam(args.estimate)
    for k in ("camera_model", "distortion_model", "resolution"):
        if a[k] != b[k]:
            raise ValueError(f"{k} differs: {a[k]}, {b[k]}")
    for k in ("intrinsics", "distortion_coeffs"):
        delta = np.subtract(b[k], a[k])
        assert np.isfinite(delta).all()
        print(f"delta {k}: {delta}")
    if "T_cam_imu" in a and "T_cam_imu" in b:
        A, B = load_transform(a), load_transform(b)
        R = A[:3, :3].T @ B[:3, :3]
        print("delta rotation [deg]:", np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))
        print("delta translation norm [mm]:", 1000*np.linalg.norm(B[:3, 3]-A[:3, 3]))
    if "timeshift_cam_imu" in a and "timeshift_cam_imu" in b:
        print("delta timeshift [ms]:", 1000*(b["timeshift_cam_imu"]-a["timeshift_cam_imu"]))
