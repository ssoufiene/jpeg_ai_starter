# Cellpose Example Images

This folder contains three small microscopy images copied from the local Cellpose
example dataset so a fresh clone can run real-image JPEG AI smoke tests without a
separate dataset download.

They are included only as examples. The repo is otherwise dataset-agnostic.

Example:

```bash
./jpegai eval examples/cellpose/test --image-glob "*_img.png" --rates 12 25 50 --out results/cellpose_smoke --overwrite
```
