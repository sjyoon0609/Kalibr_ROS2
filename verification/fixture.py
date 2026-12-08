#!/usr/bin/env python3
r"""Generate a small, noise-free Kalibr AprilGrid + IMU rosbag2 (Jammy/Humble).

In the sourced Humble + Kalibr environment, from the repository root:

  repo=$PWD
  python3 verification/fixture.py /tmp/kalibr-synthetic
  cd /tmp/kalibr-synthetic
  export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  ros2 run kalibr kalibr_calibrate_cameras --bag bag --topics /cam0/image_raw \
      --models pinhole-radtan --target target.yaml --bag-freq 5 --no-shuffle \
      --dont-show-report
  ros2 run kalibr kalibr_calibrate_imu_camera --bag bag --cams bag-camchain.yaml \
      --imu imu.yaml --target target.yaml --dont-show-report
  python3 "$repo/verification/check_results.py" .

Only the measured mono intrinsics feed the joint solve; truth.yaml is never a
solver input. The fixture has no noise, biases, rolling shutter or clock drift.
Repeatability is defined on decoded messages, not unused CDR padding bytes.
T_ab maps b coordinates into a. World is the board center, +x right, +y up,
+z toward the viewer. Camera uses optical axes (+x right, +y down, +z forward).
"""

import argparse
from array import array
from math import cos, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml


WIDTH, HEIGHT = 512, 384
K = np.array([[405., 0., 249.], [0., 417., 198.], [0., 0., 1.]])
D = np.array([-.18, .045, .0015, -.0025])  # OpenCV/Kalibr k1,k2,p1,p2
CAM_TOPIC, IMU_TOPIC = "/cam0/image_raw", "/imu0"
CAM_RATE, IMU_RATE, DURATION = 20, 200, 8
IMU_GUARD = 30  # 0.15 s of extra IMU on each end
EPOCH_NS = 100_000_000_000
SHIFT_NS = 13_000_000  # t_imu = t_cam + 0.013 s, no clock drift
GRAVITY = np.array([0., -9.80655, 0.])
ROWS, COLS, SIZE, GAP = 3, 4, .10, 3  # GAP is in tag bits (10 bits per side)
# First 12 tag36h11 codewords in Kalibr's kalibr_create_target_pdf.
CODES = (0xd5d628584, 0xd97f18b49, 0xdd280910e, 0xe479e9c98,
         0xebcbca822, 0xf31dab3ac, 0x056a5d085, 0x10652e1d4,
         0x22b1dfead, 0x265ad0472, 0x34fe91b86, 0x3ff962cd5)


def rotation(x, y, z):
    """Active Rz(z) Ry(y) Rx(x), angles in radians."""
    cx, cy, cz, sx, sy, sz = cos(x), cos(y), cos(z), sin(x), sin(y), sin(z)
    return np.array([[cz*cy, cz*sy*sx - sz*cx, cz*sy*cx + sz*sx],
                     [sz*cy, sz*sy*sx + cz*cx, sz*sy*cx - cz*sx],
                     [-sy, cy*sx, cy*cx]])


R_CI = rotation(.18, -.14, .24)
P_CI = np.array([.066, -.034, .046])  # IMU origin expressed in camera, meters


def camera_pose(t):
    """R_wc, p_wc. Vary view tilt, roll, depth and image-plane coverage."""
    r = np.diag([1., -1., -1.]) @ rotation(
        .35*sin(2.4*t + .4) + .09*sin(5.1*t),
        .41*sin(2.9*t) + .07*cos(4.5*t),
        .29*sin(3.2*t - .7) + .08*cos(4.1*t))
    center_in_camera = np.array([.15*sin(1.7*t), .094*cos(1.9*t),
                                 .74 + .13*sin(2.1*t + .2)])
    return r, -r @ center_in_camera


def imu_pose(t):
    r, p = camera_pose(t)
    return r @ R_CI, p + r @ P_CI


def imu_sample(t):
    # Differentiate the *IMU origin*, including tangential/centripetal terms
    # from its rotating lever arm. h is independent of the sampling rates.
    h = .0001
    rm, pm = imu_pose(t - h)
    r, p = imu_pose(t)
    rp, pp = imu_pose(t + h)
    skew = r.T @ ((rp - rm) / (2*h))  # [omega_body]_x = R_wi.T dR_wi/dt
    gyro = (skew - skew.T)[[2, 0, 1], [1, 2, 0]] / 2
    accel = r.T @ ((pp - 2*p + pm) / h**2 - GRAVITY)
    return gyro, accel


class Renderer:
    def __init__(self):
        pitch = 10 + GAP
        board = np.full((ROWS*pitch + GAP, COLS*pitch + GAP), 245, np.uint8)
        # Add the corner squares of the Kalibr PDF: detected corners now have
        # opposing black quadrants, which permits unbiased cornerSubPix fits.
        for i in range(ROWS + 1):
            for j in range(COLS + 1):
                board[i*pitch:i*pitch+GAP, j*pitch:j*pitch+GAP] = 15
        for tag_id, code in enumerate(CODES):
            y = (ROWS - 1 - tag_id // COLS)*pitch + GAP  # id 0 at bottom-left
            x = tag_id % COLS*pitch + GAP
            board[y:y+10, x:x+10] = 15  # 2-bit black border around 6x6 payload
            bits = np.array([int(b) for b in f"{code:036b}"]).reshape(6, 6)
            board[y+2:y+8, x+2:x+8] = 15 + 230*bits

        texels_per_bit = 16
        self.texture = board.repeat(texels_per_bit, 0).repeat(texels_per_bit, 1)
        h, w = self.texture.shape
        scale = texels_per_bit / (SIZE/10)
        self.world_to_tex = np.array([[scale, 0, (w-1)/2],
                                      [0, -scale, (h-1)/2], [0, 0, 1.]])
        # Inverse-ray rendering, 2x2 subpixels per pixel, at +/- 0.25px.
        v, u = np.indices((2*HEIGHT, 2*WIDTH), dtype=np.float32)
        uv = np.stack((u*.5 - .25, v*.5 - .25), axis=-1)
        self.rays = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, D).reshape(uv.shape)

    def image(self, t):
        r_wc, p_wc = camera_pose(t)
        r = r_wc.T
        board_to_rays = np.column_stack((r[:, :2], -r @ p_wc))
        ray_to_tex = self.world_to_tex @ np.linalg.inv(board_to_rays)
        sample = cv2.perspectiveTransform(self.rays, ray_to_tex)
        raw = cv2.remap(self.texture, sample, None, cv2.INTER_LINEAR, borderValue=245)
        return cv2.resize(raw, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def write_bag(path):
    import rosbag2_py as bag
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image, Imu

    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(path), storage_id="sqlite3"),
                bag.ConverterOptions("cdr", "cdr"))
    for topic, name in [(CAM_TOPIC, "Image"), (IMU_TOPIC, "Imu")]:
        writer.create_topic(bag.TopicMetadata(name=topic, type=f"sensor_msgs/msg/{name}",
                                              serialization_format="cdr"))
    renderer = Renderer()

    def write(topic, msg, physical_ns, header_ns, frame):
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(EPOCH_NS + header_ns, 10**9)
        msg.header.frame_id = frame
        writer.write(topic, serialize_message(msg), EPOCH_NS + physical_ns)

    # 0.15 s IMU guard intervals before and after the image sequence. Record
    # times are physical times; only image *header* stamps use the camera clock.
    for k in range(-IMU_GUARD, IMU_RATE*DURATION + IMU_GUARD + 1):
        ns = k * (10**9 // IMU_RATE)
        gyro, accel = imu_sample(k / IMU_RATE)
        imu = Imu()
        imu.orientation_covariance[0] = -1.  # no orientation measurement
        for field, value in [(imu.angular_velocity, gyro), (imu.linear_acceleration, accel)]:
            field.x, field.y, field.z = map(float, value)
        write(IMU_TOPIC, imu, ns, ns, "imu0")
        if 0 <= k <= IMU_RATE*DURATION and k % (IMU_RATE // CAM_RATE) == 0:
            img = Image()
            img.height, img.width, img.step, img.encoding = HEIGHT, WIDTH, WIDTH, "mono8"
            img.data = array("B", renderer.image(k / IMU_RATE).tobytes())
            write(CAM_TOPIC, img, ns, ns - SHIFT_NS, "cam0")
    del writer  # Humble finalizes metadata when the writer is released.


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="directory for bag, configs and ground truth")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    if (any((out / f).exists() for f in ("bag", "imu.yaml", "target.yaml", "truth.yaml"))
            or any(out.glob("bag-*"))):
        parser.error("fixture or solver results already exist; choose a fresh output directory")
    cv2.setNumThreads(1)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = R_CI, P_CI
    files = {
        "target.yaml": dict(target_type="aprilgrid", tagRows=ROWS, tagCols=COLS,
                            tagSize=SIZE, tagSpacing=GAP/10),
        # Positive estimator weights, not a random noise injection.
        "imu.yaml": dict(rostopic=IMU_TOPIC, update_rate=float(IMU_RATE),
                         accelerometer_noise_density=.01, accelerometer_random_walk=.0002,
                         gyroscope_noise_density=.001, gyroscope_random_walk=.00001),
        "truth.yaml": dict(rostopic=CAM_TOPIC, resolution=[WIDTH, HEIGHT],
                           intrinsics=[float(x) for x in K[[0, 1, 0, 1], [0, 1, 2, 2]]],
                           distortion_coeffs=D.tolist(), T_cam_imu=transform.tolist(),
                           timeshift_cam_imu=SHIFT_NS*1e-9),
    }
    # A missing ROS plugin or rendering failure must not leave a partial bag
    # that looks ready for a calibration run.
    with TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        write_bag(staging / "bag")
        for name, data in files.items():
            (staging / name).write_text(yaml.safe_dump(data, sort_keys=False))
        for name in (*files, "bag"):
            (staging / name).rename(out / name)
    print(f"Wrote {out / 'bag'}: {DURATION*CAM_RATE+1} images, "
          f"{DURATION*IMU_RATE+2*IMU_GUARD+1} IMU messages. Estimates belong in {out}.")


if __name__ == "__main__":
    main()
