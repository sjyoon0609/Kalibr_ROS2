#!/usr/bin/env python3
"""Reproduce the measured subset from the two original inner EuRoC ASL ZIPs.

python3 verification/prepare_euroc.py cam_april.zip imu_april.zip /tmp/euroc
The EuRoC calibration ZIP contains both these nested ZIPs and ROS 1 bags;
only the ASL ZIPs are needed. No ROS software is involved in this step.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile

import yaml


def select(src, dest, kind):
    sensors = ("cam0", "cam1", "imu0")
    with ZipFile(src) as z:
        def copy(name):
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))  # ZipFile verifies each member CRC.

        copy("april_6x6.yaml")
        for sensor in sensors:
            copy(f"mav0/{sensor}/sensor.yaml")
        tables = {s: z.read(f"mav0/{s}/data.csv").splitlines(keepends=True) for s in sensors}
        def stamp(line):
            return int(line.split(b",", 1)[0])

        common = sorted({stamp(x) for x in tables["cam0"][1:]} &
                        {stamp(x) for x in tables["cam1"][1:]})
        selected = common[::14] if kind == "cam_april" else common[200:600:2]
        keep = set(selected)
        if len(keep) != (104 if kind == "cam_april" else 200):
            raise ValueError(f"{src}: not the expected EuRoC {kind} input")
        for sensor, (header, *rows) in tables.items():
            lines = [header]
            for row in rows:
                ns = stamp(row)
                if sensor == "imu0":
                    if not selected[0] - 100_000_000 <= ns <= selected[-1] + 100_000_000:
                        continue
                elif ns in keep:
                    copy(f"mav0/{sensor}/data/{ns}.png")
                else:
                    continue
                lines.append(row)
            (dest / "mav0" / sensor / "data.csv").write_bytes(b"".join(lines))
        print(kind, len(common), len(keep), selected[0], selected[-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cam_zip", "imu_zip", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    for name, path in (("cam_april", a.cam_zip), ("imu_april", a.imu_zip)):
        select(path, a.output / name, name)
    imu = yaml.safe_load((a.output / "imu_april/mav0/imu0/sensor.yaml").read_text())
    noise = {k: float(imu[k]) for k in ("gyroscope_noise_density", "gyroscope_random_walk",
                                          "accelerometer_noise_density", "accelerometer_random_walk")}
    (a.output / "imu.yaml").write_text(yaml.safe_dump(dict(rostopic="/imu0", update_rate=float(imu["rate_hz"]),
                                                          **noise), sort_keys=False))
