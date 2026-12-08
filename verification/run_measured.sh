#!/usr/bin/env bash
# ROOT contains the selected EuRoC ASL inputs, target/IMU configs and native bags.
# OUT must be new: the two Kalibr CLIs derive result filenames from the bag path.
set -eo pipefail
root="$(realpath "${1:?usage: bash verification/run_measured.sh ROOT NEW_OUT}")"
out="${2:?choose a new output directory}"
mkdir "$out"
cd "$out"
ln -s "$root/bags/cam_april" mono
ln -s "$root/bags/imu_april" dynamic
export MPLBACKEND=Agg
ros2 run kalibr kalibr_calibrate_cameras --bag mono \
    --topics /cam0/image_raw --models pinhole-radtan \
    --target "$root/cam_april/april_6x6.yaml" --no-shuffle --dont-show-report \
    2>&1 | tee mono.log
for f in mono-camchain.yaml mono-report-cam.pdf mono-results-cam.txt; do test -s "$f"; done
ros2 run kalibr kalibr_calibrate_imu_camera --bag dynamic \
    --cams mono-camchain.yaml --imu "$root/imu.yaml" \
    --target "$root/imu_april/april_6x6.yaml" --dont-show-report \
    2>&1 | tee dynamic.log
for f in dynamic-camchain-imucam.yaml dynamic-imu.yaml dynamic-report-imucam.pdf dynamic-results-imucam.txt; do
    test -s "$f"
done
