# X-ray DICOM Preprocessing and Simple Inference Demo

This repository provides a complete preprocessing pipeline for **2D X-ray DICOM images**.
It includes reading raw DICOM files, extracting pixel arrays, handling spacing, resampling to a target resolution, intensity normalization, visualization, and exporting `.npy` files for deep learning workflows.

A lightweight **ResNet34 inference demo** is also included to verify that the preprocessed `.npy` output can be fed directly into a PyTorch model.

DCM samples come from MIMIC-CXR.

## Overview of Preprocessing Pipeline

The preprocessing code focuses specifically on **2D X-ray images**.
Each input DICOM is processed independently and converted into a normalized NumPy array.

The pipeline consists of:

1. **DICOM Loading**
   The script attempts to load the DICOM using `pydicom`.
   If this fails (e.g., secondary capture images), it falls back to `SimpleITK`.

   ```python
   vol, spacing, meta = load_dcm_file(path)
   ```

   * Output volume shape is always **(1, H, W)**.
   * Pixel spacing is extracted from DICOM metadata when available.
2. **Resampling to Target Spacing**
   Images are resampled to user-specified spacing using **SimpleITK**:

   ```python
   resampled = resample_to_spacing(vol, spacing, target_spacing)
   ```

   This ensures uniform resolution across all images, which is crucial for training.
3. **Intensity Normalization**
   Min–max normalization maps pixel values to the range **0–1**:

   ```python
   resampled = normalize_intensity(resampled)
   ```

   This removes device-specific intensity differences.
4. **Saving Preprocessed Data**
   The result is saved as a `.npy` file in the path  `./processed_npy/`:

   ```python
   save_npy(resampled, out_path)
   ```
5. **Visualization (Optional)**
   The script can display the processed image or save it as `.png` in the path `./vis/`:

   ```python
   visualize_preprocessing(out_path, save_path=...)
   ```

## Command Line Usage

```bash
python preprocess_xray.py \
    --input-dir path/to/dicom_folder \
    --output-dir path/to/output_npy \
    --spacing 1.0 1.0 1.0 \
    --visualize \
    --save-vis-dir path/to/vis_output
```

### Arguments


| Argument         | Description                    |
| ---------------- | ------------------------------ |
| `--input-dir`    | Folder containing`.dcm` files  |
| `--output-dir`   | Folder to save`.npy` files     |
| `--spacing`      | Target spacing`(z, y, x)`      |
| `--no-normalize` | Disable min–max normalization |
| `--visualize`    | Enable visualization           |
| `--save-vis-dir` | Directory to save`.png` images |

## Code Explanation

### Loading a DICOM

```python
def load_dcm_file(path):
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)
    arr = arr[np.newaxis, ...]        # Ensure shape = (1, H, W)
```

Spacing is read from:

```python
pixel_spacing = ds.PixelSpacing  # (dy, dx)
```

### Resampling

SimpleITK resamples the image based on original vs. new spacing:

```python
resampler = sitk.ResampleImageFilter()
resampler.SetOutputSpacing(new_spacing)
resampler.SetInterpolator(sitk.sitkLinear)
```

### Intensity Normalization

```python
scaled = (volume - vmin) / (vmax - vmin)
```

### Visualization

Supports displaying or saving the processed image.

## Folder Processing

The main function iterates over DICOMs:

```python
process_folder(
    input_dir=args.input_dir,
    output_dir=args.output_dir,
    target_spacing=tuple(args.spacing),
    normalize=not args.no_normalize,
    visualize=args.visualize,
    save_vis_dir=args.save_vis_dir,
)
```

## Simple Inference Demo (ResNet34)

This section demonstrates how to load a preprocessed `.npy` file into PyTorch and run a forward pass.

### 1. Load the `.npy` File

```python
volume = np.load(npy_path)

if volume.ndim == 2:
    volume = volume[np.newaxis, np.newaxis, ...]  # (1,1,H,W)
elif volume.ndim == 3:
    volume = volume[np.newaxis, ...]              # (1,1,H,W)

tensor_volume = torch.from_numpy(volume).float()
```

### 2. Load a Single-Channel ResNet34

```python
model = models.resnet34(weights=None)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.eval()
```

The first convolution layer is modified for **1-channel (X-ray)** input.

### 3. Forward Pass

```python
with torch.no_grad():
    output = model(tensor_volume)
    print("Output shape:", output.shape)
```

This verifies that the exported `.npy` file is compatible with downstream deep learning models.
