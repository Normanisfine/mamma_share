#!/usr/bin/env python3
"""Convert DanceNet3D COLMAP sparse cameras to MAMMA calibration YAML."""

from __future__ import annotations

import argparse
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


CAMERA_MODEL_PARAM_COUNTS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
}

SEQUENCES = {
    "AttitudePromenade": Path("/home/mj/data/danceNet3D/s5_wpcd/AttitudePromenade/AttitudePromenade/images_and_masks"),
    "SalsaTurns": Path("/home/mj/data/danceNet3D/s5_wpcd/SalsaTurns/images_and_masks"),
}

CAMERAS = [
    "0028", "0103", "0244", "0385", "0406", "0879", "1000", "1040",
    "1100", "1116", "1169", "1171", "1228", "1246", "1265", "1285",
    "1318", "1362", "1487", "1516", "1634", "1705", "1753", "1973",
    "2129", "2448", "2543", "4320", "8540",
]


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]


@dataclass(frozen=True)
class ColmapImage:
    qvec: tuple[float, float, float, float]
    tvec: tuple[float, float, float]
    camera_id: int
    name: str


def read_next_bytes(fid: BinaryIO, num_bytes: int, fmt: str):
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise EOFError(f"Expected {num_bytes} bytes, got {len(data)}")
    return struct.unpack("<" + fmt, data)


def read_null_terminated_string(fid: BinaryIO) -> str:
    chars = bytearray()
    while True:
        c = fid.read(1)
        if c == b"":
            raise EOFError("Unexpected EOF while reading image name")
        if c == b"\x00":
            return chars.decode("utf-8")
        chars.extend(c)


def read_cameras_binary(path: Path) -> dict[int, ColmapCamera]:
    cameras: dict[int, ColmapCamera] = {}
    with path.open("rb") as fid:
        (num_cameras,) = read_next_bytes(fid, 8, "Q")
        for _ in range(num_cameras):
            camera_id, model_id, width, height = read_next_bytes(fid, 24, "iiQQ")
            if model_id not in CAMERA_MODEL_PARAM_COUNTS:
                raise ValueError(f"Unsupported COLMAP camera model id {model_id} in {path}")
            model, num_params = CAMERA_MODEL_PARAM_COUNTS[model_id]
            params = read_next_bytes(fid, 8 * num_params, "d" * num_params)
            cameras[int(camera_id)] = ColmapCamera(int(camera_id), model, int(width), int(height), tuple(float(x) for x in params))
    return cameras


def read_images_binary(path: Path) -> dict[str, ColmapImage]:
    images: dict[str, ColmapImage] = {}
    with path.open("rb") as fid:
        (num_images,) = read_next_bytes(fid, 8, "Q")
        for _ in range(num_images):
            packed = read_next_bytes(fid, 64, "idddddddi")
            qvec = tuple(float(x) for x in packed[1:5])
            tvec = tuple(float(x) for x in packed[5:8])
            camera_id = int(packed[8])
            name = read_null_terminated_string(fid)
            (num_points2d,) = read_next_bytes(fid, 8, "Q")
            fid.seek(num_points2d * 24, os.SEEK_CUR)
            images[Path(name).stem] = ColmapImage(qvec=qvec, tvec=tvec, camera_id=camera_id, name=name)
    return images


def qvec_to_rotmat(qvec: tuple[float, float, float, float]) -> list[list[float]]:
    w, x, y, z = qvec
    n = math.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n
    return [
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*z*x + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*z*x - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
    ]


def camera_center_world(qvec: tuple[float, float, float, float], tvec: tuple[float, float, float]) -> list[float]:
    # COLMAP stores p_cam = R_cw * p_world + t_cw. Camera center is -R_cw^T t_cw.
    r = qvec_to_rotmat(qvec)
    return [-(r[0][i] * tvec[0] + r[1][i] * tvec[1] + r[2][i] * tvec[2]) for i in range(3)]


def inverse_quat(qvec: tuple[float, float, float, float]) -> list[float]:
    w, x, y, z = qvec
    n = math.sqrt(w*w + x*x + y*y + z*z)
    return [w/n, -x/n, -y/n, -z/n]


def intrinsics_and_distortion(camera: ColmapCamera) -> tuple[list[float], list[float]]:
    p = camera.params
    if camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = p
        return [f, f, cx, cy], [0.0, 0.0, 0.0, 0.0]
    if camera.model == "PINHOLE":
        fx, fy, cx, cy = p
        return [fx, fy, cx, cy], [0.0, 0.0, 0.0, 0.0]
    if camera.model == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p
        return [f, f, cx, cy], [k1, 0.0, 0.0, 0.0]
    if camera.model == "RADIAL":
        f, cx, cy, k1, k2 = p
        return [f, f, cx, cy], [k1, k2, 0.0, 0.0]
    if camera.model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        return [fx, fy, cx, cy], [k1, k2, p1, p2]
    raise ValueError(f"Unsupported camera model {camera.model}")


def complete_reference_frame(seq_root: Path, start_frame: int = 1) -> Path:
    for frame_dir in sorted(p for p in seq_root.iterdir() if p.is_dir() and p.name.isdigit() and int(p.name) >= start_frame):
        sparse = frame_dir / "sparse" / "0"
        if not (sparse / "cameras.bin").exists() or not (sparse / "images.bin").exists():
            continue
        images_dir = frame_dir / "images"
        if all((images_dir / f"{cam}.png").exists() for cam in CAMERAS):
            return frame_dir
    raise FileNotFoundError(f"No complete reference frame with sparse calibration under {seq_root}")


def yaml_list(values: list[float] | tuple[float, ...]) -> str:
    return "[" + ", ".join(f"{float(v):.12g}" for v in values) + "]"


def convert_sequence(name: str, src_root: Path, out_path: Path) -> dict[str, object]:
    frame_dir = complete_reference_frame(src_root)
    sparse = frame_dir / "sparse" / "0"
    cameras = read_cameras_binary(sparse / "cameras.bin")
    images = read_images_binary(sparse / "images.bin")

    missing = [cam for cam in CAMERAS if cam not in images]
    if missing:
        raise KeyError(f"{name}: missing camera poses for {missing}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("# Generated from DanceNet3D COLMAP sparse calibration.\n")
        f.write(f"# sequence: {name}\n")
        f.write(f"# reference_frame: {frame_dir.name}\n")
        f.write("cameras:\n")
        for cam_name in CAMERAS:
            image = images[cam_name]
            camera = cameras[image.camera_id]
            intr, dist = intrinsics_and_distortion(camera)
            center = camera_center_world(image.qvec, image.tvec)
            quat_wc = inverse_quat(image.qvec)
            f.write(f"  \"{cam_name}\":\n")
            f.write("    camera_model: pinhole\n")
            f.write("    distortion_model: radtan\n")
            f.write(f"    intrinsics: {yaml_list(intr)}\n")
            f.write(f"    distortion_coeffs: {yaml_list(dist)}\n")
            f.write(f"    resolution: [{camera.width}, {camera.height}]\n")
            f.write(f"    translation: {yaml_list(center)}\n")
            f.write(f"    rotation_quaternion: {yaml_list(quat_wc)}\n")
    return {"sequence": name, "reference_frame": int(frame_dir.name), "calibration": str(out_path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "dancenet3d_120" / "calib")
    args = parser.parse_args()

    results = []
    for name, src_root in SEQUENCES.items():
        results.append(convert_sequence(name, src_root, args.out_dir / f"{name}.yaml"))

    for result in results:
        print(f"{result['sequence']}: wrote {result['calibration']} from source frame {result['reference_frame']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
