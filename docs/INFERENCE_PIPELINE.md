# DanceNet3D MAMMA Inference Pipeline

This workspace runs MAMMA on the 120-frame DanceNet3D sequences:

- `AttitudePromenade`
- `SalsaTurns`

The pipeline reconstructs a single person's SMPL-X body and motion from 29
calibrated cameras. It runs the following dependency chain:

```text
source frames + COLMAP cameras
        │
        ├── prepare_dancenet3d_120.py
        ├── convert_colmap_to_mamma_calib.py
        │
        ▼
ma_cap → ma_masks → ma_2d → ma_3d → ma_vis
```

## Data preparation

`scripts/prepare_dancenet3d_120.py` creates a MAMMA camera-major image layout
using symlinks; it does not duplicate the source data. The target layout is:

```text
data/dancenet3d_120/footage/<sequence>/images/<camera>/000000.png … 000119.png
```

`scripts/convert_colmap_to_mamma_calib.py` converts each dance's COLMAP sparse
camera data into a MAMMA calibration YAML:

```text
data/dancenet3d_120/calib/AttitudePromenade.yaml
data/dancenet3d_120/calib/SalsaTurns.yaml
```

Each sequence has its own capture descriptor in `configs/captures/`, which
lists the 29 cameras and the corresponding calibration file.

## Inference stages

| Stage | What it does | Main output |
|---|---|---|
| `ma_cap` | Builds calibrated image manifests from the camera-major frames. | Per-camera `IOI_*.npz` manifests. |
| `ma_masks` | Detects the person and propagates SAM2 masks across frames and cameras. | Binary masks at `<camera>/masks/mask_<frame>_<body>.png`. |
| `ma_2d` | Uses MammaNet and those masks to estimate dense 2D landmarks, visibility, and contact. | One `<camera>.npz` per camera. |
| `ma_3d` | Optimizes the multi-view observations into one SMPL-X body sequence. | SMPL-X parameters plus vertices/joints over time. |
| `ma_vis` | Creates the final preview and per-camera model overlays. | `preview.mp4`, overlays, and `scene.rrd`. |

The input photographs being human-only is helpful, but MAMMA still needs
explicit per-frame binary masks for multi-view association. `ma_masks`
generates that mask layout. `ma_2d` then consumes it rather than running its
fallback online detector.

## Run command

Run both sequences:

```bash
cd /home/mj/human_model/mamma_work

MPLBACKEND=Agg \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
XDG_CACHE_HOME="$PWD/.cache" \
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" \
MAMBA_ROOT_PREFIX="$PWD/.micromamba" \
/home/mj/3dgs/yard_process/micromamba/bin/micromamba run -n mamma \
bash scripts/run_dancenet3d_120.sh
```

Run only SalsaTurns (or substitute `AttitudePromenade.json`):

```bash
cd /home/mj/human_model/mamma_work/repos/mamma

MPLBACKEND=Agg \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
XDG_CACHE_HOME=/home/mj/human_model/mamma_work/.cache \
MPLCONFIGDIR=/home/mj/human_model/mamma_work/.cache/matplotlib \
YOLO_CONFIG_DIR=/home/mj/human_model/mamma_work/.cache/ultralytics \
MAMBA_ROOT_PREFIX=/home/mj/human_model/mamma_work/.micromamba \
/home/mj/3dgs/yard_process/micromamba/bin/micromamba run -n mamma \
python -m inference run \
  --cfg ../../configs/presets/dancenet3d_120.yaml \
  --capture ../../configs/captures/SalsaTurns.json \
  --out-tag dancenet3d_120 -v
```

## Full-sequence runs

The completed 120-frame trial uses a separate `dancenet3d_120` dataset and
output tag. To process every complete source frame without overwriting it, run:

```bash
cd /home/mj/human_model/mamma_work

XDG_CACHE_HOME="$PWD/.cache" \
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" \
MAMBA_ROOT_PREFIX="$PWD/.micromamba" \
/home/mj/3dgs/yard_process/micromamba/bin/micromamba run -n mamma \
bash scripts/run_dancenet3d_full.sh
```

This creates `data/dancenet3d_full/` and uses the `dancenet3d_full` output tag.
The currently available complete-frame counts are 814 for AttitudePromenade and
729 for SalsaTurns. They have separate presets because MAMMA needs a distinct
end-frame value for each sequence.

`MPLBACKEND=Agg` is important for unattended runs: it avoids a Tk GUI-backend
shutdown crash during segmentation. The wrapper script also sets this default.

## GPU environment

The RTX 5090 requires a PyTorch CUDA build that supports `sm_120`; this
workspace uses PyTorch CUDA 12.8. The MAMMA environment also needs:

- `ffmpeg` for 2D preview videos and final video generation;
- `detectron2`, imported by the 2D stage;
- a CUDA-compatible `pytorch_sdf` build for the SMPL-X optimizer.

The local source at `repos/pytorch_sdf/` contains the compatibility changes
used to build `pytorch_sdf` against CUDA 12.8 and the installed PyTorch. MAMMA
itself has one local preview-video compatibility change: it resolves `ffmpeg`
from the active environment instead of requiring `/usr/bin/ffmpeg`.

## Results

For a sequence named `<sequence>`, all results are under:

```text
repos/mamma/output/ma_<stage>/dancenet3d_120/<sequence>/<sequence>/
```

The primary deliverables are:

```text
ma_3d/.../smplx_params_body_id-00.npz  # SMPL-X shape and per-frame pose/motion
ma_3d/.../verts_joints_body_id-00.npz  # per-frame mesh vertices and joints
ma_vis/.../preview.mp4                 # reconstructed preview
ma_vis/.../overlay/<camera>.mp4        # model overlay for each camera
ma_vis/.../scene.rrd                   # Rerun scene data
```

`ma_3d/.../DONE` and `ma_vis/.../DONE` confirm a complete 3D reconstruction
and visualization respectively.

## Reusing identity shape across sequences

When two sequences show the same person but one outfit exposes body shape more
reliably (for example, SalsaTurns in jeans versus AttitudePromenade in a
skirt), use the reliable sequence's 120-frame `smplx_betas` as a fixed shape
prior. AP still fits its own per-frame pose and translation from its cameras.

`run_ma_3d.py` supports `--init-betas-npz` and `--freeze-betas` for this
purpose. The guided result is written to a new output tag; it does not replace
the ordinary AP reconstruction. The full AP guided result in this workspace is:

```text
repos/mamma/output/ma_3d/dancenet3d_full_salsa_shape/AttitudePromenade_full/AttitudePromenade/
repos/mamma/output/ma_vis/dancenet3d_full_salsa_shape/AttitudePromenade_full/AttitudePromenade/preview.mp4
```

The stored AP `smplx_betas` are exactly the Salsa 120-frame values. The guided
AP motion contains 813 usable frames.

## Resume behavior

Every stage writes a `DONE` marker after success. On rerun, the pipeline skips
completed stages. The segmentation stage also reuses an existing camera's
`masks.npy`, so a segmentation interruption resumes from completed cameras
instead of starting again.

To see failures, inspect the per-stage logs:

```text
repos/mamma/output/logs/jobs/<user>/dancenet3d_120/<stage>/<sequence>.err
repos/mamma/output/logs/jobs/<user>/dancenet3d_120/<stage>/<sequence>.out
```
