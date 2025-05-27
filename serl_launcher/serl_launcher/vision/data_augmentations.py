import torch
import torch.nn.functional as F
import numpy as np
from functools import partial
from torchvision.transforms import functional as TF
from einops import rearrange

def random_crop(img, padding):
    """PyTorch implementation of random crop with padding"""
    h, w = img.shape[-3], img.shape[-2]
    crop_h = torch.randint(0, 2*padding+1, (1,)).item()
    crop_w = torch.randint(0, 2*padding+1, (1,)).item()

    # Pad the image
    img = img.permute(2, 0, 1).unsqueeze(0)  # 转为 [1, C, H, W]
    padded_img = F.pad(img, (padding, padding, padding, padding), mode='replicate')
    padded_img = padded_img.squeeze(0).permute(1, 2, 0)  # 转回 [H, W, C]

    # Crop the image
    final_img = padded_img[..., crop_h:crop_h+h, crop_w:crop_w+w, :]
    return final_img

def batched_random_crop(img, padding, num_batch_dims=1):
    """PyTorch implementation of batched random crop"""
    original_shape = img.shape
    img = img.reshape(-1, *img.shape[num_batch_dims:])

    # Apply random crop to each image in batch
    cropped = torch.stack([random_crop(x, padding) for x in img])

    # Restore original shape
    return cropped.reshape(original_shape)

def resize(image, image_dim):
    """PyTorch implementation of bilinear resize"""
    assert len(image_dim) == 2
    return F.interpolate(image, size=image_dim, mode='bilinear', align_corners=False)

def _maybe_apply(apply_fn, inputs, apply_prob):
    """Conditional application of transform"""
    if torch.rand(1) <= apply_prob:
        return apply_fn(inputs)
    return inputs

def _gaussian_blur_single_image(image, kernel_size, sigma):
    """PyTorch implementation of Gaussian blur"""
    # Create 1D Gaussian kernel
    x = torch.arange(-kernel_size//2, kernel_size//2+1, dtype=torch.float32)
    blur_filter = torch.exp(-x**2/(2*sigma**2))
    blur_filter = blur_filter / blur_filter.sum()

    # Expand to 2D kernel
    blur_filter = blur_filter.view(1, 1, -1, 1).repeat(1, 1, 1, 1)
    return TF.conv2d(image, blur_filter, padding='same')

def _random_gaussian_blur(image, kernel_size, sigma_min, sigma_max, apply_prob):
    """Random Gaussian blur with probability"""
    sigma = torch.empty(1).uniform_(sigma_min, sigma_max)
    return _maybe_apply(
        lambda x: _gaussian_blur_single_image(x, kernel_size, sigma),
        image,
        apply_prob
    )

def rgb_to_hsv(rgb):
    """Convert RGB to HSV"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    max_val = torch.max(rgb, dim=-1)[0]
    min_val = torch.min(rgb, dim=-1)[0]
    delta = max_val - min_val

    h = torch.zeros_like(max_val)
    mask = delta != 0

    idx = (max_val == r) & mask
    h[idx] = (g[idx] - b[idx])[idx] / delta[idx]

    idx = (max_val == g) & mask
    h[idx] = 2.0 + (b[idx] - r[idx]) / delta[idx]

    idx = (max_val == b) & mask
    h[idx] = 4.0 + (r[idx] - g[idx]) / delta[idx]

    h = (h / 6.0) % 1.0
    s = torch.where(max_val > 0, delta / max_val, torch.zeros_like(max_val))
    v = max_val

    return torch.stack([h, s, v], dim=-1)

def hsv_to_rgb(hsv):
    """Convert HSV to RGB"""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    h = (h % 1.0) * 6.0
    c = v * s
    x = c * (1 - torch.abs((h % 2) - 1))

    rgb = torch.zeros_like(hsv)
    idx = (0 <= h) & (h < 1)
    rgb[idx, 0] = c[idx]
    rgb[idx, 1] = x[idx]

    idx = (1 <= h) & (h < 2)
    rgb[idx, 0] = x[idx]
    rgb[idx, 1] = c[idx]

    idx = (2 <= h) & (h < 3)
    rgb[idx, 1] = c[idx]
    rgb[idx, 2] = x[idx]

    idx = (3 <= h) & (h < 4)
    rgb[idx, 1] = x[idx]
    rgb[idx, 2] = c[idx]

    idx = (4 <= h) & (h < 5)
    rgb[idx, 0] = x[idx]
    rgb[idx, 2] = c[idx]

    idx = (5 <= h) & (h < 6)
    rgb[idx, 0] = c[idx]
    rgb[idx, 2] = x[idx]

    rgb += (v - c).unsqueeze(-1)
    return rgb

def adjust_brightness(rgb, delta):
    """Adjust brightness"""
    return rgb + delta

def adjust_contrast(rgb, factor):
    """Adjust contrast"""
    mean = torch.mean(rgb, dim=(-3, -2), keepdim=True)
    return factor * (rgb - mean) + mean

def adjust_saturation(hsv, factor):
    """Adjust saturation"""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    s = torch.clamp(s * factor, 0, 1)
    return torch.stack([h, s, v], dim=-1)

def adjust_hue(hsv, delta):
    """Adjust hue"""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    h = (h + delta) % 1.0
    return torch.stack([h, s, v], dim=-1)

def _to_grayscale(rgb):
    """Convert to grayscale"""
    weights = torch.tensor([0.2989, 0.5870, 0.1140], device=rgb.device)
    gray = torch.tensordot(rgb, weights, dims=([-1], [0]))
    return gray.unsqueeze(-1).repeat(1, 1, 3)

def color_transform(
    image,
    brightness=0,
    contrast=0,
    saturation=0,
    hue=0,
    to_grayscale_prob=0,
    color_jitter_prob=1,
    apply_prob=1,
    shuffle=True
):
    """PyTorch implementation of color jitter"""
    if torch.rand(1) > apply_prob:
        return image

    # Convert to HSV for some operations
    hsv = rgb_to_hsv(image)

    # Apply grayscale with probability
    if torch.rand(1) <= to_grayscale_prob:
        return _to_grayscale(image)

    # Apply color jitter with probability
    if torch.rand(1) > color_jitter_prob:
        return image

    # Determine order of operations
    order = torch.randperm(4) if shuffle else torch.arange(4)

    for i in order:
        if brightness > 0 and i == 0:
            delta = torch.empty(1).uniform_(-brightness, brightness)
            image = adjust_brightness(image, delta)

        if contrast > 0 and i == 1:
            factor = torch.empty(1).uniform_(1-contrast, 1+contrast)
            image = adjust_contrast(image, factor)

        if saturation > 0 and i == 2:
            factor = torch.empty(1).uniform_(1-saturation, 1+saturation)
            hsv = adjust_saturation(hsv, factor)
            image = hsv_to_rgb(hsv)

        if hue > 0 and i == 3:
            delta = torch.empty(1).uniform_(-hue, hue)
            hsv = adjust_hue(hsv, delta)
            image = hsv_to_rgb(hsv)

    return torch.clamp(image, 0, 1)

def random_flip(image):
    """Random horizontal flip"""
    if torch.rand(1) <= 0.5:
        return torch.flip(image, [-2])  # Flip width dimension
    return image

def gaussian_blur(image, blur_divider=10.0, sigma_min=0.1, sigma_max=2.0, apply_prob=1.0):
    """Gaussian blur transform"""
    kernel_size = int(image.shape[-3] / blur_divider)
    if kernel_size % 2 == 0:
        kernel_size += 1  # Ensure odd kernel size

    sigma = torch.empty(1).uniform_(sigma_min, sigma_max)
    return _maybe_apply(
        lambda x: TF.gaussian_blur(x, kernel_size=[kernel_size, kernel_size], sigma=sigma),
        image,
        apply_prob
    )

def solarize(image, threshold, apply_prob):
    """Solarize transform"""
    def _apply(img):
        return torch.where(img < threshold, img, 1.0 - img)

    return _maybe_apply(_apply, image, apply_prob)
