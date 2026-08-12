# MAMMA DanceNet3D Share

This is a lightweight, shareable version of the local MAMMA experiment used to
reconstruct SMPL-X motion for the DanceNet3D captures `AttitudePromenade` and
`SalsaTurns`.

## Contents

```text
mamma_share/
├── repos/mamma/       # MAMMA source plus local compatibility/workflow changes
├── scripts/           # DanceNet3D image-layout and COLMAP-calibration helpers
├── configs/           # Capture descriptors and MAMMA presets
├── docs/              # Pipeline and calibration notes
└── data/              # empty local-data mount point (ignored by Git)
```

The preparation script creates a camera-major MAMMA input layout using
symlinks, so it does not copy DanceNet3D images. The calibration helper converts
the source COLMAP camera files to the YAML format used by MAMMA. See
[`docs/INFERENCE_PIPELINE.md`](docs/INFERENCE_PIPELINE.md) for the full run
sequence and outputs.

## Deliberately excluded

The repository ignores raw/derived DanceNet3D data, SMPL-X and model weights,
environments, caches, MAMMA runtime outputs, exports, videos, checkpoints, and
other large binary artifacts. Obtain required datasets and model assets through
their original licenses and download scripts; regenerate outputs locally.

The local source changes include CUDA/optimizer compatibility adjustments,
support for reusing a SMPL-X identity shape across sequences, and FFmpeg
discovery from the active environment.
