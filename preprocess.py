import os
import argparse
from typing import Optional, Tuple

import numpy as np
import pydicom
import SimpleITK as sitk
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import torch.nn as nn
import torchvision.models as models



def load_dcm_file(path: str) -> Tuple[np.ndarray, Tuple[float, float, float], dict]:
    """Load a 2D X-ray DICOM as (1, H, W) float32, with spacing."""
    ds = None
    try:
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(np.float32)
    except Exception:
        sitk_img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)

    # Ensure shape is (1, H, W)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]

    # Spacing
    spacing_y, spacing_x = 1.0, 1.0
    if ds is not None:
        pixel_spacing = getattr(ds, 'PixelSpacing', None)
        if pixel_spacing is not None:
            spacing_y, spacing_x = float(pixel_spacing[0]), float(pixel_spacing[1])
    spacing = (1.0, spacing_y, spacing_x)  # z, y, x

    return arr.astype(np.float32), spacing, {}




def resample_to_spacing(volume: np.ndarray, original_spacing: Tuple[float, float, float],
                        new_spacing: Tuple[float, float, float]) -> np.ndarray:
    """Resample a 3D numpy volume (Z,H,W) from original_spacing to new_spacing using SimpleITK.
    Returns numpy array in the same (Z,H,W) ordering.
    """
    # Convert numpy -> SimpleITK (expects array as z,y,x)
    sitk_img = sitk.GetImageFromArray(volume)
    # SimpleITK spacing expects (x, y, z)
    sitk_img.SetSpacing((original_spacing[2], original_spacing[1], original_spacing[0]))

    orig_size = np.array(sitk_img.GetSize(), dtype=int)
    orig_spacing = np.array(sitk_img.GetSpacing())  # (x,y,z)
    new_spacing_sitk = (new_spacing[2], new_spacing[1], new_spacing[0])

    new_size = np.round(orig_size * (np.array(orig_spacing) / np.array(new_spacing_sitk))).astype(int)
    new_size = [int(s) if s > 0 else 1 for s in new_size]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing_sitk)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(sitk_img.GetDirection())
    resampler.SetOutputOrigin(sitk_img.GetOrigin())
    resampler.SetInterpolator(sitk.sitkLinear)

    resampled = resampler.Execute(sitk_img)
    res_np = sitk.GetArrayFromImage(resampled)  # back to (Z,H,W)
    return res_np.astype(np.float32)


def normalize_intensity(volume: np.ndarray, out_range: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """Scale image intensities to out_range (default 0-1) using min/max normalization.
    If the volume is constant, returns zeros.
    """
    vmin = float(np.nanmin(volume))
    vmax = float(np.nanmax(volume))
    if vmax - vmin < 1e-6:
        return np.zeros_like(volume, dtype=np.float32) + float(out_range[0])
    scaled = (volume - vmin) / (vmax - vmin)
    scaled = scaled * (out_range[1] - out_range[0]) + out_range[0]
    return scaled.astype(np.float32)


def save_npy(volume: np.ndarray, out_path: str):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.save(out_path, volume)


def visualize_preprocessing(npy_path: str, cmap: str = 'gray', save_path: Optional[str] = None):
    """Load a .npy and either show the middle slice (popup) or save it to disk.

    If save_path is provided, the image will be saved as a PNG at that path.
    """
    arr = np.load(npy_path)
    # If more than one slice, choose middle slice
    if arr.ndim == 3:
        z = arr.shape[0] // 2
        img = arr[z]
    elif arr.ndim == 2:
        img = arr
    else:
        raise ValueError('Unsupported numpy array shape for visualization: %s' % (arr.shape,))

    # Normalize display range for saving/showing
    vmin, vmax = float(img.min()), float(img.max())
    if vmax == vmin:
        vmax = vmin + 1.0

    if save_path:
        out_dir = os.path.dirname(save_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        # Use matplotlib.imsave which honors cmap and vmin/vmax
        plt.imsave(save_path, img, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        plt.figure(figsize=(6, 6))
        plt.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        plt.axis('off')
        plt.title(os.path.basename(npy_path))
        plt.show()


def process_folder(input_dir: str, output_dir: str, target_spacing: Tuple[float, float, float],
                   normalize: bool = True, visualize: bool = False, save_vis_dir: Optional[str] = None):

    os.makedirs(output_dir, exist_ok=True)
    files = [f for f in os.listdir(input_dir) if f.lower().endswith('.dcm')]

    for fname in tqdm(files, desc='Processing DICOMs'):
        path = os.path.join(input_dir, fname)
        try:
            vol, spacing, meta = load_dcm_file(path)

            # Resample (optional)
            resampled = resample_to_spacing(vol, spacing, target_spacing)

            # Normalize to 0-1
            if normalize:
                resampled = normalize_intensity(resampled)

            # Save .npy
            out_name = os.path.splitext(fname)[0] + '.npy'
            out_path = os.path.join(output_dir, out_name)
            save_npy(resampled, out_path)

            # Visualization
            if visualize:
                if save_vis_dir:
                    vis_name = os.path.splitext(out_name)[0] + '.png'
                    vis_path = os.path.join(save_vis_dir, vis_name)
                    visualize_preprocessing(out_path, save_path=vis_path)
                else:
                    visualize_preprocessing(out_path)

        except Exception as e:
            print(f'Failed processing {path}: {e}')


def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess 2D X-ray DICOM files.')
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--spacing', nargs=3, type=float, default=[1.0, 1.0, 1.0])
    parser.add_argument('--no-normalize', action='store_true')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--save-vis-dir', type=str, default=None)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    process_folder(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_spacing=tuple(args.spacing),
        normalize=(not args.no_normalize),
        visualize=args.visualize,
        save_vis_dir=args.save_vis_dir,
    )
    
    # 测试一下
    # -----------------------------
    # Load preprocessed npy
    # -----------------------------
    npy_path = r'D:\Work_File\X_ray_Prepro\processed_npy\2a2277a9-b0ded155-c0de8eb9-c124d10e-82c5caab.npy' # 根据你的保存路径调整
    volume = np.load(npy_path)  # shape: (Z,H,W) 或 (1,H,W)

    # Convert to tensor (B,C,D,H,W)
    if volume.ndim == 2:  # (H,W)
        volume = volume[np.newaxis, np.newaxis, ...]  # (1,1,H,W)
    elif volume.ndim == 3:  # (1,H,W)
        volume = volume[np.newaxis, ...]  # (1,1,H,W)

    tensor_volume = torch.from_numpy(volume).float()

    # -----------------------------
    # Load 2D ResNet34
    # -----------------------------
    model = models.resnet34(weights=None)
    # Modify first conv layer for single-channel input (default is 3 channels)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.eval()

    # -----------------------------
    # Forward pass
    # -----------------------------
    with torch.no_grad():
        output = model(tensor_volume)
        print("Output shape:", output.shape)
        