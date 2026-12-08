#!/usr/bin/env python3
"""Check actual Kalibr estimates against fixture.py truth, not solver exit codes.

Usage: python3 verification/check_results.py /tmp/kalibr-synthetic [--mono-only]
Expects the default bag-{camchain.yaml,results-cam.txt,camchain-imucam.yaml,
results-imucam.txt} next to truth.yaml. No ROS environment is needed.
"""

import argparse
from pathlib import Path
import re
import sys

import numpy as np
import yaml


def numeric(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite {shape} value; got {value}")
    return a


def limit(name, value, maximum):
    print(f"{name}: {value:.6g} (limit {maximum:g})")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} outside tolerance")


def distortion(coeffs):
    # k1/k2 correlate on a finite image. Compare their actual displacement
    # on rays throughout the observed field instead of extrapolating k2 alone.
    x, y = np.meshgrid(np.linspace(-.50, .50, 11), np.linspace(-.40, .40, 9))
    k1, k2, p1, p2 = coeffs
    r2 = x*x + y*y
    radial = r2*(k1 + k2*r2)
    return np.stack((x*radial + 2*p1*x*y + p2*(r2 + 2*x*x),
                     y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y), axis=-1)


def check(out, mono_only):
    def load(name):
        return yaml.safe_load((out / name).read_text())

    truth = load("truth.yaml")
    ref_k = numeric(truth["intrinsics"], (4,))
    ref_d = numeric(truth["distortion_coeffs"], (4,))
    mono = load("bag-camchain.yaml")["cam0"]
    expected = {"rostopic": truth["rostopic"], "resolution": truth["resolution"],
                "camera_model": "pinhole", "distortion_model": "radtan"}
    for key, value in expected.items():
        if mono[key] != value:
            raise ValueError(f"mono {key}: {mono[key]} != {value}")
    k = numeric(mono["intrinsics"], (4,))
    d = numeric(mono["distortion_coeffs"], (4,))
    print(f"Mono [fx, fy, cx, cy]: {k}; [k1, k2, p1, p2]: {d}")
    limit("max focal relative error", max(abs(k[:2] / ref_k[:2] - 1)), .02)
    limit("max principal point error [px]", max(abs(k[2:] - ref_k[2:])), 4.)
    delta = ref_k[:2] * (distortion(d) - distortion(ref_d))
    limit("max distortion displacement error [px]", np.linalg.norm(delta, axis=-1).max(), 1.5)

    report = (out / "bag-results-cam.txt").read_text()
    m = re.search(r"reprojection error: \[([^,\]]+), ([^\]]+)\] \+- \[([^,\]]+), ([^\]]+)\]",
                  report)
    if not m:
        raise ValueError("mono report lacks reprojection mean/std")
    # E[||e||^2] = mean_x^2 + mean_y^2 + std_x^2 + std_y^2
    limit("mono reprojection RMS [px]", np.linalg.norm(numeric(m.groups(), (4,))), .6)
    if mono_only:
        return

    joint = load("bag-camchain-imucam.yaml")["cam0"]
    for key in (*expected, "intrinsics", "distortion_coeffs"):
        if mono[key] != joint[key]:
            raise ValueError(f"joint {key} differs from mono input")
    est = numeric(joint["T_cam_imu"], (4, 4))
    ref = numeric(truth["T_cam_imu"], (4, 4))
    r = est[:3, :3]
    if (not np.allclose(est[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0)
            or abs(np.linalg.det(r) - 1) > 1e-6):
        raise ValueError("T_cam_imu is not a proper rigid transform")
    cos_angle = (np.trace(ref[:3, :3].T @ r) - 1) / 2
    shift = float(numeric(joint["timeshift_cam_imu"], ()))
    print(f"Joint T_cam_imu:\n{est}\nt_imu - t_cam [s]: {shift:.8f}")
    limit("rotation geodesic error [deg]", np.degrees(np.arccos(np.clip(cos_angle, -1, 1))), 2.)
    limit("translation norm error [m]", np.linalg.norm(est[:3, 3] - ref[:3, 3]), .015)
    limit("absolute time offset error [ms]", 1000*abs(shift - truth["timeshift_cam_imu"]), 3.)

    report = (out / "bag-results-imucam.txt").read_text()
    # Only match physical-unit residuals (the report also has normalized ones).
    for label, maximum in [("Reprojection error (cam0) [px]", .6),
                           ("Gyroscope error (imu0) [rad/s]", .025),
                           ("Accelerometer error (imu0) [m/s^2]", .20)]:
        m = re.search(re.escape(label) + r":\s*mean ([^,\s]+),", report)
        if not m:
            raise ValueError(f"joint report lacks {label} mean")
        limit("joint mean " + label, float(m[1]), maximum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mono-only", action="store_true", help="check the first solver only")
    args = parser.parse_args()
    try:
        check(args.output, args.mono_only)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        sys.exit(f"FAIL: {exc}")
    print("PASS")
