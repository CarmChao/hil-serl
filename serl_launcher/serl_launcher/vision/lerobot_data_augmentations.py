# pytorch_data_augmentations.py
"""
数据增强 - PyTorch 版本
对应 serl_launcher.vision.data_augmentations
"""

import torch
import torch.nn.functional as F
from typing import Dict, Iterable, Tuple, Optional
import random


def random_crop(img: torch.Tensor, padding: int = 4) -> torch.Tensor:
    """随机裁剪"""
    # img: (C, H, W) or (B, C, H, W)
    if img.ndim == 3:
        _, h, w = img.shape
        img = F.pad(img, [padding] * 4, mode='replicate')
        top = random.randint(0, 2 * padding)
        left = random.randint(0, 2 * padding)
        return img[:, top:top + h, left:left + w]
    else:
        b, _, h, w = img.shape
        img = F.pad(img, [padding] * 4, mode='replicate')
        crops = []
        for i in range(b):
            top = random.randint(0, 2 * padding)
            left = random.randint(0, 2 * padding)
            crops.append(img[i:i+1, :, top:top + h, left:left + w])
        return torch.cat(crops, dim=0)


def batched_random_crop(
    img: torch.Tensor, 
    padding: int = 4, 
    num_batch_dims: int = 2
) -> torch.Tensor:
    """批量随机裁剪"""
    original_shape = img.shape
    
    # 展平批量维度
    if num_batch_dims == 2:
        # (B1, B2, C, H, W) -> (B1*B2, C, H, W)
        img = img.view(-1, *img.shape[-3:])
    
    img = random_crop(img, padding)
    
    # 恢复形状
    if num_batch_dims == 2:
        img = img.view(*original_shape[:-2], *img.shape[-2:])
    
    return img


def random_flip(img: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """随机水平翻转"""
    if random.random() < p:
        return torch.flip(img, dims=[-1])
    return img


def color_jitter(
    img: torch.Tensor,
    brightness: float = 0.1,
    contrast: float = 0.1,
    saturation: float = 0.1,
    hue: float = 0.1,
) -> torch.Tensor:
    """颜色抖动"""
    # img: (C, H, W), 值范围 [0, 1]
    
    # Brightness
    if brightness > 0:
        factor = 1.0 + random.uniform(-brightness, brightness)
        img = img * factor
    
    # Contrast
    if contrast > 0:
        factor = 1.0 + random.uniform(-contrast, contrast)
        mean = img.mean()
        img = (img - mean) * factor + mean
    
    # Saturation (简化实现)
    if saturation > 0 and img.shape[0] == 3:
        factor = 1.0 + random.uniform(-saturation, saturation)
        gray = img.mean(dim=0, keepdim=True)
        img = img * factor + gray * (1 - factor)
    
    # Hue (简化实现 - 通道偏移)
    if hue > 0 and img.shape[0] == 3:
        factor = random.uniform(-hue, hue)
        img = img + factor
    
    return img.clamp(0, 1)


def gaussian_blur(
    img: torch.Tensor,
    sigma_min: float = 0.1,
    sigma_max: float = 2.0,
    kernel_size: int = 5,
) -> torch.Tensor:
    """高斯模糊"""
    sigma = random.uniform(sigma_min, sigma_max)
    
    # 创建高斯核
    x = torch.arange(kernel_size, dtype=img.dtype, device=img.device) - kernel_size // 2
    kernel_1d = torch.exp(-x**2 / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d.unsqueeze(0) * kernel_1d.unsqueeze(1)
    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
    
    # 对每个通道应用
    if img.ndim == 3:
        img = img.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    
    c = img.shape[1]
    kernel = kernel_2d.expand(c, 1, kernel_size, kernel_size)
    
    padding = kernel_size // 2
    img = F.conv2d(img, kernel, padding=padding, groups=c)
    
    if squeeze:
        img = img.squeeze(0)
    
    return img


def solarize(img: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Solarize 效果"""
    return torch.where(img > threshold, 1 - img, img)


def make_batch_augmentation_func(
    image_keys: Iterable[str],
    crop_padding: int = 4,
    brightness: float = 0.1,
    contrast: float = 0.1,
    saturation: float = 0.1,
    hue: float = 0.1,
    color_jitter_prob: float = 0.8,
    blur_sigma_min: float = 0.1,
    blur_sigma_max: float = 2.0,
    blur_apply_prob: float = 0.5,
    solarize_threshold: float = 0.5,
    solarize_apply_prob: float = 0.3,
    rgb_augmentations: bool = True,
    depth_augmentations: bool = True,
    normalize_rgb: bool = True,
    rgb_input_range: Tuple[float, float] = (0, 255),
):
    """
    创建批量数据增强函数 - PyTorch 版本
    """
    if rgb_augmentations is True:
        rgb_augmentations = ['crop', 'flip', 'color', 'blur', 'solarize']
    if depth_augmentations is True:
        depth_augmentations = ['crop', 'flip']
    
    def _normalize_rgb(img: torch.Tensor) -> torch.Tensor:
        if normalize_rgb:
            img = img.float()
            img = (img - rgb_input_range[0]) / (rgb_input_range[1] - rgb_input_range[0])
        return img
    
    def _denormalize_rgb(img: torch.Tensor) -> torch.Tensor:
        if normalize_rgb:
            img = img * (rgb_input_range[1] - rgb_input_range[0]) + rgb_input_range[0]
            if rgb_input_range[1] == 255:
                img = img.round().to(torch.uint8)
        return img
    
    def augment_image(img: torch.Tensor, is_depth: bool) -> torch.Tensor:
        """增强单个图像"""
        current_augmentations = depth_augmentations if is_depth else rgb_augmentations
        original_shape = img.shape
        
        # 归一化
        if not is_depth:
            img = _normalize_rgb(img)
        
        # Crop
        if 'crop' in current_augmentations:
            img = batched_random_crop(img, padding=crop_padding, num_batch_dims=2)
        
        # Flip
        if 'flip' in current_augmentations:
            if random.random() < 0.5:
                img = torch.flip(img, dims=[-1])
        
        # Color jitter (RGB only)
        if 'color' in current_augmentations and not is_depth:
            if random.random() < color_jitter_prob:
                # 对每个 batch 应用
                if img.ndim >= 4:
                    shape = img.shape
                    img = img.view(-1, *img.shape[-3:])
                    imgs = []
                    for i in range(img.shape[0]):
                        imgs.append(color_jitter(
                            img[i], brightness, contrast, saturation, hue
                        ))
                    img = torch.stack(imgs)
                    img = img.view(shape)
                else:
                    img = color_jitter(img, brightness, contrast, saturation, hue)
        
        # Blur (RGB only)
        if 'blur' in current_augmentations and not is_depth:
            if random.random() < blur_apply_prob:
                if img.ndim >= 4:
                    shape = img.shape
                    img = img.view(-1, *img.shape[-3:])
                    img = gaussian_blur(img, blur_sigma_min, blur_sigma_max)
                    img = img.view(shape)
                else:
                    img = gaussian_blur(img, blur_sigma_min, blur_sigma_max)
        
        # Solarize (RGB only)
        if 'solarize' in current_augmentations and not is_depth:
            if random.random() < solarize_apply_prob:
                img = solarize(img, solarize_threshold)
        
        # 反归一化
        if not is_depth:
            img = _denormalize_rgb(img)
        
        return img.view(original_shape)
    
    def data_augmentation_fn(observations: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """增强观测"""
        augmented = {}
        for key, value in observations.items():
            if key in image_keys:
                is_depth = 'depth' in key
                augmented[key] = augment_image(value, is_depth)
            else:
                augmented[key] = value
        return augmented
    
    def augment_batch(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """增强整个 batch"""
        batch = dict(batch)  # 复制
        batch["observations"] = data_augmentation_fn(batch["observations"])
        batch["next_observations"] = data_augmentation_fn(batch["next_observations"])
        return batch
    
    return augment_batch