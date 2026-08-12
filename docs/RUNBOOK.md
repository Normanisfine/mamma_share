# Runbook

## 1. Prepare the image layout

```bash
cd /home/mj/human_model/mamma_work
python3 scripts/prepare_dancenet3d_120.py
```

This creates symlinks under:

```text
data/dancenet3d_120/footage/
├── AttitudePromenade/images/<camera>/000000.png ... 000119.png
└── SalsaTurns/images/<camera>/000000.png ... 000119.png
```

The source images remain in `/home/mj/data/danceNet3D/s5_wpcd`.

## 2. Convert calibration

```bash
cd /home/mj/human_model/mamma_work
python3 scripts/convert_colmap_to_mamma_calib.py
```

This writes:

```text
data/dancenet3d_120/calib/AttitudePromenade.yaml
data/dancenet3d_120/calib/SalsaTurns.yaml
```

The two dances use separate capture descriptors because MAMMA capture JSON has one calibration path per capture.

## 3. Check MAMMA assets

From the cloned repo:

```bash
cd /home/mj/human_model/mamma_work/repos/mamma
python -m inference doctor
```

Install the MAMMA environment and weights per `repos/mamma/docs/INSTALL.md` if
doctor reports missing assets.

For an RTX 5090, use a PyTorch build that supports CUDA capability `sm_120`
(CUDA 12.8 or newer). Verify that MAMMA can execute a CUDA tensor before a
long run:

```bash
cd /home/mj/human_model/mamma_work
XDG_CACHE_HOME="$PWD/.cache" \
MAMBA_ROOT_PREFIX="$PWD/.micromamba" \
/home/mj/3dgs/yard_process/micromamba/bin/micromamba run -n mamma \
python -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda'))"
```

This workspace's tested RTX 5090 environment also includes `ffmpeg`,
`detectron2`, and a locally built CUDA-compatible `pytorch_sdf` at
`repos/pytorch_sdf/`. The latter is required by `ma_3d` for SMPL-X fitting.
The run wrapper sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` so the trusted
MAMMA landmark checkpoint loads under PyTorch 2.6+.

## 4. Run both 120-frame dances

```bash
cd /home/mj/human_model/mamma_work
XDG_CACHE_HOME="$PWD/.cache" \
MPLBACKEND=Agg \
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" \
MAMBA_ROOT_PREFIX="$PWD/.micromamba" \
/home/mj/3dgs/yard_process/micromamba/bin/micromamba run -n mamma \
bash scripts/run_dancenet3d_120.sh
```

Outputs are written by MAMMA under:

```text
repos/mamma/output/ma_*/dancenet3d_120/<sequence>/<sequence>/
```

For example, AttitudePromenade masks are written to
`repos/mamma/output/ma_masks/dancenet3d_120/AttitudePromenade/AttitudePromenade/`.
After a successful full run, the final visualizations are in the matching
`ma_vis` directory. If a run is interrupted, rerunning the command resumes
from completed `masks.npy` camera caches and completed stage `DONE` markers.

## 5. Results to use

For each sequence, the final preview and camera overlays are under:

```text
repos/mamma/output/ma_vis/dancenet3d_120/<sequence>/<sequence>/
```

The fitted SMPL-X parameters and per-frame vertices/joints (motion data) are:

```text
repos/mamma/output/ma_3d/dancenet3d_120/<sequence>/<sequence>/
├── smplx_params_body_id-00.npz
└── verts_joints_body_id-00.npz
```
