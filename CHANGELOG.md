# Changelog

## 2026-07-08

- Created `mamma_work` as an isolated MAMMA experiment workspace.
- Cloned upstream `https://github.com/cuevhv/mamma` into `repos/mamma`.
- Added local 120-frame DanceNet3D preset and capture descriptor.
- Added symlink-based DanceNet3D preparation script for `AttitudePromenade` and
  `SalsaTurns`.
- Added local run wrapper and documentation.
- Documented the remaining calibration conversion requirement.
- Added COLMAP sparse to MAMMA YAML calibration converter.
- Added per-dance capture descriptors so each sequence can use its own calibration.

