# Data: WATERMARK channels

The experiments use the measured underwater acoustic channels **BCH1**, **KAU1** and **KAU2** from the
WATERMARK benchmark (P. van Walree et al., FFI, Norway). They are not included in this repository.

1. Download `WatermarkV1.zip` from FFI: https://www.ffi.no/en/research/watermark
2. From `Watermark/input/channels/<CH>/mat/` take the `.mat` files of BCH1 (4 files), KAU1 (16) and KAU2 (16).
3. Put them in this layout (any parent folder works; the code searches recursively for `BCH1_001.mat`):

```
data/
  BCH1/BCH1_001.mat ... BCH1_004.mat
  KAU1/KAU1_001.mat ... KAU1_016.mat
  KAU2/KAU2_001.mat ... KAU2_016.mat
```

On Kaggle, zip the three folders, upload the zip as a private Dataset and attach it to the notebook.

Each file holds a time-varying impulse response `h` (snapshots x delay taps) with its sampling rates
`fs_tau` (delay) and `fs_t` (time): BCH1 582 x 2044 at 20 kHz, KAU1/KAU2 258 x 1024 at 8 kHz.
