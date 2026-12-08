#!/usr/bin/env bash
# Run in a new shell after sourcing Humble and the installed Kalibr overlay.
set -eo pipefail
: "${ROS_DISTRO:?source /opt/ros/humble/setup.bash and the install overlay first}"
test "${ROS_VERSION:-}" = 2 && test "$ROS_DISTRO" = humble || exit 1
export MPLBACKEND=Agg
ros2 pkg executables kalibr
/usr/bin/python3 - <<'PY'
import importlib
import sys
for module in ("numpy_eigen", "sm", "aslam_cv", "aslam_cameras_april",
               "aslam_cv_backend", "aslam_backend", "bsplines", "aslam_splines",
               "incremental_calibration", "kalibr_errorterms", "kalibr_common",
               "kalibr_camera_calibration", "kalibr_imu_camera_calibration"):
    print(module, importlib.import_module(module).__file__)
from aslam_cv import Time
from aslam_backend import Optimizer2
assert Time(2, 7).toNSec() == 2_000_000_007
assert not ({"rosbag", "rospy", "roslib"} & sys.modules.keys())
print("Time(2, 7) = 2000000007 ns;", Optimizer2)
PY
for cli in kalibr_calibrate_cameras kalibr_calibrate_imu_camera; do
    ros2 run kalibr "$cli" --help
done
