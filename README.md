
# Introduction

This repository is a ROS 2 port of Kalibr. It provides ROS 2 compatibility and workflow integration while preserving the original Kalibr calibration methods. No fundamental algorithmic changes have been made.

# Ubuntu 22.04 / ROS 2 Humble

Start in this repository's root with the Humble underlay sourced. Install the
build tools and resolve dependencies from the manifests. Jammy provides
`python3-igraph` as a deb but rosdep does not define its key; if you install
that deb yourself, skip just that key.

```bash
source /opt/ros/humble/setup.bash
sudo apt-get install build-essential cmake clang ninja-build python3-rosdep \
  python3-colcon-common-extensions python3-igraph
# If rosdep has never been initialized on this machine: sudo rosdep init
rosdep update --rosdistro humble
rosdep install --from-paths src --ignore-src --rosdistro humble --skip-keys python3-igraph -y
export CC=clang CXX=clang++ MAKEFLAGS=-j2 CMAKE_BUILD_PARALLEL_LEVEL=2
colcon build --packages-up-to kalibr --executor sequential \
  --cmake-args -GNinja -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG' \
  -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
bash verification/smoke.sh
python3 verification/test_readers.py -v
```

This builds the native C++ optimizer and Python extensions; it does not
require ROS 1, a bag converter, ROS nodes or bag playback. Use a fresh clone
or build directory if switching compiler/generator in an existing workspace.
`--packages-select kalibr` alone assumes all internal dependencies are already
installed. Build and calibrate with the **system Python** matching Humble.

For a reproducible end-to-end check, generate the moving AprilGrid fixture and
run the two actual optimizers, headless:

```bash
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WS="$PWD"
python3 verification/fixture.py /tmp/kalibr-synthetic  # choose a new directory
cd /tmp/kalibr-synthetic
ros2 run kalibr kalibr_calibrate_cameras --bag bag --topics /cam0/image_raw \
  --models pinhole-radtan --target target.yaml --bag-freq 5 --no-shuffle --dont-show-report
ros2 run kalibr kalibr_calibrate_imu_camera --bag bag --cams bag-camchain.yaml \
  --imu imu.yaml --target target.yaml --dont-show-report
python3 "$WS/verification/check_results.py" .
cd "$WS"
```

For measured data, the [EuRoC Calibration Datasets](https://doi.org/10.3929/ethz-b-000690084)
archive includes `cam_april.zip` and `imu_april.zip` in ASL format. Extract the
two inner ZIP files (not the `.bag` files), then:

```bash
python3 verification/prepare_euroc.py cam_april.zip imu_april.zip /tmp/euroc
python3 verification/asl_bag.py /tmp/euroc/cam_april/mav0 /tmp/euroc/bags/cam_april --sensors cam0 cam1
python3 verification/asl_bag.py /tmp/euroc/imu_april/mav0 /tmp/euroc/bags/imu_april
python3 verification/audit.py /tmp/euroc/bags/imu_april --imu /imu0
KALIBR_MEASURED_ROOT=/tmp/euroc python3 verification/test_extraction.py -v
bash verification/run_measured.sh /tmp/euroc /tmp/euroc-results
```

# Example commands to run calibration

## Camera calibration (single camera)

```bash
source install/setup.bash
ros2 run kalibr kalibr_calibrate_cameras \
  --target april_6x6.yaml \
  --models pinhole-radtan \
  --topics /cam0/image_raw \
  --bag cam_april \
  --bag-freq 10.0
```

## Camera calibration (stereo)

```bash
source install/setup.bash
ros2 run kalibr kalibr_calibrate_cameras \
  --target april_6x6.yaml \
  --models pinhole-radtan pinhole-radtan \
  --topics /cam0/image_raw /cam1/image_raw \
  --bag cam_april \
  --bag-freq 10.0
```

## IMU-Camera calibration

```bash
source install/setup.bash
ros2 run kalibr kalibr_calibrate_imu_camera \
  --target april_6x6.yaml \
  --imu imu_adis16448.yaml \
  --imu-models calibrated \
  --cams cam_april-camchain.yaml \
  --bag imu_april
```

# Additional Commands

## List available Kalibr executables

```bash
source install/setup.bash
ros2 pkg executables kalibr
```

## Show `ros2 run` help

```bash
source install/setup.bash
ros2 run kalibr kalibr_calibrate_cameras --help
```

```bash
source install/setup.bash
ros2 run kalibr kalibr_calibrate_imu_camera --help
```

## Show `ros2 launch` arguments

```bash
ros2 launch kalibr calibrate_cameras.launch.py --show-args
ros2 launch kalibr calibrate_imu_camera.launch.py --show-args
ros2 launch kalibr calibrate_multi_imu.launch.py --show-args
```

# Acknowledgements

Special thanks to the original Kalibr project and its contributors for the foundational work and open-source release:

- [ETH Zurich ASL Kalibr](https://github.com/ethz-asl/kalibr)

This repository is also informed by the following review paper on wide-angle camera calibration:

- [Geometric Wide-Angle Camera Calibration: A Review and Comparative Study](https://arxiv.org/abs/2306.09014v2)
