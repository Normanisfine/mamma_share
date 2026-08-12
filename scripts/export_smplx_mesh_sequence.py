#!/usr/bin/env python3
"""Export MAMMA SMPL-X results as binary PLY frame sequences for Blender.

PLY is natively importable by Blender and is substantially smaller and faster
to write than one ASCII OBJ per frame.  The script also copies a compact
SMPL-X motion package (pose, betas, translations, contacts) next to the mesh
frames, so the sequence can be retargeted later instead of relying only on
the baked meshes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def write_ply(path: Path, vertices: np.ndarray, face_rows: np.ndarray) -> None:
    """Write one binary little-endian triangle mesh PLY."""
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(face_rows)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as handle:
        handle.write(header)
        np.asarray(vertices, dtype="<f4").tofile(handle)
        face_rows.tofile(handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verts-npz", type=Path, required=True)
    parser.add_argument("--params-npz", type=Path, required=True)
    parser.add_argument("--faces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--rotate-x-deg", type=float, default=0.0,
                        help="Bake an X-axis rotation into every exported vertex.")
    parser.add_argument("--translate-z", type=float, default=0.0,
                        help="Bake a world-space Z translation (meters) into every exported vertex.")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    mesh_dir = args.out / "meshes_ply"
    mesh_dir.mkdir(exist_ok=True)

    faces = np.load(args.faces).astype("<i4", copy=False)
    face_rows = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    face_rows["count"] = 3
    face_rows["indices"] = faces

    with np.load(args.verts_npz, allow_pickle=True) as source:
        vertices = source["pred_vertices"]
    if vertices.ndim != 3 or vertices.shape[2] != 3:
        raise ValueError(f"Expected [frames, vertices, 3], got {vertices.shape}")
    if vertices.shape[1] <= int(faces.max()):
        raise ValueError("Face topology references vertices not present in the result")

    theta = np.deg2rad(args.rotate_x_deg)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)

    for index, frame_vertices in enumerate(vertices, start=1):
        transformed = np.asarray(frame_vertices, dtype=np.float32).copy()
        y = transformed[:, 1].copy()
        z = transformed[:, 2].copy()
        transformed[:, 1] = cos_theta * y - sin_theta * z
        transformed[:, 2] = sin_theta * y + cos_theta * z + args.translate_z
        write_ply(mesh_dir / f"{index:06d}.ply", transformed, face_rows)
        if index == 1 or index == len(vertices) or index % 100 == 0:
            print(f"{args.name}: exported {index}/{len(vertices)} frames", flush=True)

    with np.load(args.params_npz, allow_pickle=True) as source:
        motion = {key: source[key] for key in source.files}
    np.savez_compressed(args.out / "smplx_motion.npz", **motion)

    manifest = {
        "sequence": args.name,
        "format": "binary_little_endian_ply",
        "frame_count": int(len(vertices)),
        "vertices_per_frame": int(vertices.shape[1]),
        "triangles_per_frame": int(len(faces)),
        "mesh_directory": "meshes_ply",
        "motion_file": "smplx_motion.npz",
        "baked_rotate_x_degrees": args.rotate_x_deg,
        "baked_translate_z_meters": args.translate_z,
        "notes": "Import any .ply frame in Blender. All frames use identical SMPL-X topology.",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
