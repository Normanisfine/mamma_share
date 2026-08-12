# Calibration Notes

MAMMA accepts calibration as YAML, OpenCV JSON, or XCP. See
`repos/mamma/docs/YOUR-DATA.md`.

The current DanceNet3D raw folders contain COLMAP sparse files under each frame:

```text
images_and_masks/<frame>/sparse/0/cameras.bin
images_and_masks/<frame>/sparse/0/images.bin
images_and_masks/<frame>/sparse/0/cameras.txt
images_and_masks/<frame>/sparse/0/images.txt
```

`cameras.txt` provides intrinsics. `images.txt` provides per-image poses. A
conversion step is needed to build a single MAMMA calibration file:

```yaml
cameras:
  "0028":
    camera_model: pinhole
    distortion_model: radtan
    intrinsics: [fx, fy, cx, cy]
    distortion_coeffs: [0, 0, 0, 0, 0]
    resolution: [800, 1280]
    translation: [tx, ty, tz]
    rotation_quaternion: [w, x, y, z]
```

Use a single reference frame for all cameras, then verify the coordinate-frame
convention against MAMMA's loader before trusting 3D results.


## Local converter

Run `python3 scripts/convert_colmap_to_mamma_calib.py` from `mamma_work`. It reads the first complete frame with COLMAP sparse binary files for each dance, inverts COLMAP world-to-camera poses to MAMMA camera-in-world poses, and writes per-dance YAML files.
