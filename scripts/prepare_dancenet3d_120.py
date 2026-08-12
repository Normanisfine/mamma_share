#!/usr/bin/env python3
"""Prepare a camera-major DanceNet3D image symlink layout for MAMMA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CAMERAS = [
    "0028", "0103", "0244", "0385", "0406", "0879", "1000", "1040",
    "1100", "1116", "1169", "1171", "1228", "1246", "1265", "1285",
    "1318", "1362", "1487", "1516", "1634", "1705", "1753", "1973",
    "2129", "2448", "2543", "4320", "8540",
]

SEQUENCES = {
    "AttitudePromenade": {
        "src": Path("/home/mj/data/danceNet3D/s5_wpcd/AttitudePromenade/AttitudePromenade/images_and_masks"),
        "start_frame": 1,
    },
    "SalsaTurns": {
        "src": Path("/home/mj/data/danceNet3D/s5_wpcd/SalsaTurns/images_and_masks"),
        "start_frame": 1,
    },
}


def link_frame(src: Path, dest: Path, overwrite: bool) -> None:
    if dest.exists() or dest.is_symlink():
        if not overwrite:
            return
        dest.unlink()
    dest.symlink_to(src)


def prepare_sequence(name: str, spec: dict[str, object], out_root: Path, frames: int | None, overwrite: bool) -> dict[str, object]:
    src_root = Path(spec["src"])
    start_frame = int(spec["start_frame"])
    seq_root = out_root / "footage" / name / "images"
    missing: list[str] = []
    frame_map: list[dict[str, int]] = []
    linked = 0

    for cam in CAMERAS:
        (seq_root / cam).mkdir(parents=True, exist_ok=True)

    candidate_dirs = sorted(
        p for p in src_root.iterdir()
        if p.is_dir() and p.name.isdigit() and int(p.name) >= start_frame
    )
    valid_frames = [
        int(p.name) for p in candidate_dirs
        if all((p / "images" / f"{cam}.png").exists() for cam in CAMERAS)
    ]
    if frames is not None:
        valid_frames = valid_frames[:frames]

    if frames is not None and len(valid_frames) < frames:
        missing.append(
            f"Only found {len(valid_frames)} complete frames at or after {start_frame}; requested {frames}."
        )

    for out_idx, src_frame in enumerate(valid_frames):
        src_frame_dir = src_root / f"{src_frame:07d}" / "images"
        frame_map.append({"out_frame": out_idx, "src_frame": src_frame})
        for cam in CAMERAS:
            src_img = src_frame_dir / f"{cam}.png"
            dest_img = seq_root / cam / f"{out_idx:06d}.png"
            if not src_img.exists():
                missing.append(str(src_img))
                continue
            link_frame(src_img, dest_img, overwrite)
            linked += 1

    return {
        "name": name,
        "src_root": str(src_root),
        "start_frame": start_frame,
        "frames": len(valid_frames),
        "frame_map": frame_map,
        "cameras": CAMERAS,
        "linked_images": linked,
        "missing_images": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "dancenet3d_120")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--all-frames", action="store_true", help="Link every complete source frame for each sequence.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "calib").mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema": "mamma_work.dancenet3d_120.v1",
        "out_root": str(args.out_root),
        "frames_per_sequence": "all" if args.all_frames else args.frames,
        "layout": "footage/<sequence>/images/<camera>/<zero_based_frame>.png",
        "sequences": [],
        "calibration_expected": str(args.out_root / "calib" / "dancenet3d.yaml"),
    }

    for name, spec in SEQUENCES.items():
        manifest["sequences"].append(
            prepare_sequence(name, spec, args.out_root, None if args.all_frames else args.frames, args.overwrite)
        )

    manifest_path = args.out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    missing = sum(len(seq["missing_images"]) for seq in manifest["sequences"])
    print(f"Wrote {manifest_path}")
    if missing:
        print(f"Missing {missing} images; inspect manifest before running MAMMA.")
        return 1
    print("Prepared DanceNet3D symlink layout.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
