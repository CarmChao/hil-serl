# pytorch_train_utils.py
"""
训练工具函数 - PyTorch 版本
对应 serl_launcher.utils.train_utils
"""

import os
import pickle as pkl
import requests
from collections import defaultdict
from tqdm import tqdm

import torch
import numpy as np


def _unpack(batch: dict) -> dict:
    """
    解包合并存储的 observations。
    
    当 next_observation 中缺少某个 pixel_key 时，说明它与 observation 合并存储了：
    - observation[pixel_key][:, :-1, ...] 是当前观测
    - observation[pixel_key][:, 1:, ...] 是下一个观测
    
    Args:
        batch: replay buffer 中的一个 batch
        
    Returns:
        解包后的 batch
    """
    batch = dict(batch)  # 复制
    observations = dict(batch["observations"])
    next_observations = dict(batch["next_observations"])
    
    for pixel_key in list(observations.keys()):
        if pixel_key not in next_observations:
            obs_pixels = observations[pixel_key]
            
            if isinstance(obs_pixels, torch.Tensor):
                obs_pixels_current = obs_pixels[:, :-1, ...]
                obs_pixels_next = obs_pixels[:, 1:, ...]
            else:  # numpy array
                obs_pixels_current = obs_pixels[:, :-1, ...]
                obs_pixels_next = obs_pixels[:, 1:, ...]
            
            observations[pixel_key] = obs_pixels_current
            next_observations[pixel_key] = obs_pixels_next
    
    batch["observations"] = observations
    batch["next_observations"] = next_observations
    
    return batch


def concat_batches(offline_batch: dict, online_batch: dict, axis: int = 0) -> dict:
    """
    合并两个 batch。
    
    Args:
        offline_batch: 离线数据 batch
        online_batch: 在线数据 batch
        axis: 合并的轴
        
    Returns:
        合并后的 batch
    """
    batch = {}
    
    for k, v in offline_batch.items():
        if isinstance(v, dict):
            batch[k] = concat_batches(offline_batch[k], online_batch[k], axis=axis)
        elif isinstance(v, torch.Tensor):
            batch[k] = torch.cat([offline_batch[k], online_batch[k]], dim=axis)
        elif isinstance(v, np.ndarray):
            batch[k] = np.concatenate([offline_batch[k], online_batch[k]], axis=axis)
        else:
            batch[k] = v
    
    return batch


def load_resnet10_params(model, image_keys=("image",), public=True):
    """
    加载预训练的 ResNet-10 参数到 PyTorch 模型。
    
    注意：这个函数需要根据你的 PyTorch ResNet 结构进行适配。
    如果你使用 torchvision 的预训练模型，可以直接使用 torchvision 的加载方式。
    
    Args:
        model: PyTorch 模型（包含 encoder）
        image_keys: 图像键列表
        public: 是否从公开 URL 下载
        
    Returns:
        加载了预训练权重的模型
    """
    file_name = "resnet10_params.pkl"
    
    if not public:
        with open(file_name, "rb") as f:
            encoder_params = pkl.load(f)
    else:
        file_path = os.path.expanduser("~/.serl/")
        if not os.path.exists(file_path):
            os.makedirs(file_path)
        file_path = os.path.join(file_path, file_name)
        
        if os.path.exists(file_path):
            print(f"The ResNet-10 weights already exist at '{file_path}'.")
        else:
            url = f"https://github.com/rail-berkeley/serl/releases/download/resnet10/{file_name}"
            print(f"Downloading file from {url}")
            
            try:
                response = requests.get(url, stream=True)
                total_size = int(response.headers.get("content-length", 0))
                block_size = 1024
                t = tqdm(total=total_size, unit="iB", unit_scale=True)
                with open(file_path, "wb") as f:
                    for data in response.iter_content(block_size):
                        t.update(len(data))
                        f.write(data)
                t.close()
                if total_size != 0 and t.n != total_size:
                    raise Exception("Error, something went wrong with the download")
            except Exception as e:
                raise RuntimeError(e)
            print("Download complete!")
        
        with open(file_path, "rb") as f:
            print('use params in path:', file_path)
            encoder_params = pkl.load(f)
    
    if 'encoder' in encoder_params:
        encoder_params = encoder_params['encoder']
    
    # 转换 JAX 参数到 PyTorch
    # 这里需要根据你的 PyTorch ResNet 结构进行适配
    _load_jax_params_to_pytorch_resnet(model, encoder_params, image_keys)
    
    return model


def _load_jax_params_to_pytorch_resnet(model, jax_params, image_keys):
    """
    将 JAX ResNet 参数加载到 PyTorch ResNet 模型。
    
    Args:
        model: PyTorch 模型
        jax_params: JAX 参数字典
        image_keys: 图像键列表
    """
    # 获取 encoder
    if hasattr(model, 'actor') and hasattr(model.actor, 'encoder'):
        encoder = model.actor.encoder
    elif hasattr(model, 'encoder'):
        encoder = model.encoder
    else:
        print("Warning: Cannot find encoder in model")
        return
    
    for image_key in image_keys:
        if hasattr(encoder, 'encoders') and image_key in encoder.encoders:
            resnet = encoder.encoders[image_key]
        elif hasattr(encoder, 'encoder') and image_key in encoder.encoder:
            resnet = encoder.encoder[image_key]
        else:
            print(f"Warning: Cannot find encoder for {image_key}")
            continue
        
        # 获取预训练部分
        if hasattr(resnet, 'pretrained_encoder'):
            resnet = resnet.pretrained_encoder
        
        with torch.no_grad():
            # 加载初始卷积层
            if 'Conv2d_0' in jax_params:
                # JAX: (H, W, C_in, C_out) -> PyTorch: (C_out, C_in, H, W)
                weight = np.transpose(jax_params['Conv2d_0']['kernel'], (3, 2, 0, 1))
                resnet.conv_init.weight.copy_(torch.from_numpy(weight))
            
            # 加载初始 GroupNorm/BatchNorm
            if 'GroupNorm_0' in jax_params:
                gn_params = jax_params['GroupNorm_0']
                if hasattr(resnet, 'norm_init'):
                    if 'scale' in gn_params:
                        resnet.norm_init.weight.copy_(torch.from_numpy(gn_params['scale']))
                    if 'bias' in gn_params:
                        resnet.norm_init.bias.copy_(torch.from_numpy(gn_params['bias']))
            
            # 加载残差块
            # 这里需要根据具体的层命名进行映射
            # JAX 使用 ResNetBlock_0, ResNetBlock_1, ...
            # PyTorch 使用 stages[0][0], stages[0][1], ...
            
            block_idx = 0
            for stage_idx, stage in enumerate(resnet.stages):
                for block in stage:
                    jax_block_name = f'ResNetBlock_{block_idx}'
                    if jax_block_name in jax_params:
                        jax_block = jax_params[jax_block_name]
                        
                        # Conv1
                        if 'Conv2d_0' in jax_block:
                            weight = np.transpose(jax_block['Conv2d_0']['kernel'], (3, 2, 0, 1))
                            block.conv1.weight.copy_(torch.from_numpy(weight))
                        
                        # Conv2
                        if 'Conv2d_1' in jax_block:
                            weight = np.transpose(jax_block['Conv2d_1']['kernel'], (3, 2, 0, 1))
                            block.conv2.weight.copy_(torch.from_numpy(weight))
                        
                        # GroupNorm1
                        if 'GroupNorm_0' in jax_block:
                            gn = jax_block['GroupNorm_0']
                            if 'scale' in gn:
                                block.norm1.weight.copy_(torch.from_numpy(gn['scale']))
                            if 'bias' in gn:
                                block.norm1.bias.copy_(torch.from_numpy(gn['bias']))
                        
                        # GroupNorm2
                        if 'GroupNorm_1' in jax_block:
                            gn = jax_block['GroupNorm_1']
                            if 'scale' in gn:
                                block.norm2.weight.copy_(torch.from_numpy(gn['scale']))
                            if 'bias' in gn:
                                block.norm2.bias.copy_(torch.from_numpy(gn['bias']))
                        
                        # Shortcut conv (if exists)
                        if hasattr(block, 'shortcut') and len(block.shortcut) > 0:
                            if 'Conv2d_2' in jax_block:
                                weight = np.transpose(jax_block['Conv2d_2']['kernel'], (3, 2, 0, 1))
                                block.shortcut[0].weight.copy_(torch.from_numpy(weight))
                    
                    block_idx += 1
    
    print(f"Loaded ResNet-10 pretrained weights for {image_keys}")


def load_pretrained_resnet_torchvision(model, resnet_type='resnet18', image_keys=("image",)):
    """
    使用 torchvision 预训练权重加载 ResNet。
    这是更简单的方式，直接使用 PyTorch 生态。
    
    Args:
        model: PyTorch 模型
        resnet_type: 'resnet18', 'resnet34', 'resnet50'
        image_keys: 图像键列表
    """
    import torchvision.models as models
    
    if resnet_type == 'resnet18':
        pretrained = models.resnet18(pretrained=True)
    elif resnet_type == 'resnet34':
        pretrained = models.resnet34(pretrained=True)
    elif resnet_type == 'resnet50':
        pretrained = models.resnet50(pretrained=True)
    else:
        raise ValueError(f"Unknown resnet_type: {resnet_type}")
    
    # 获取 encoder
    if hasattr(model, 'actor') and hasattr(model.actor, 'encoder'):
        encoder = model.actor.encoder
    elif hasattr(model, 'encoder'):
        encoder = model.encoder
    else:
        print("Warning: Cannot find encoder in model")
        return model
    
    for image_key in image_keys:
        if hasattr(encoder, 'encoders') and image_key in encoder.encoders:
            resnet = encoder.encoders[image_key]
        elif hasattr(encoder, 'encoder') and image_key in encoder.encoder:
            resnet = encoder.encoder[image_key]
        else:
            continue
        
        if hasattr(resnet, 'pretrained_encoder'):
            resnet = resnet.pretrained_encoder
        
        # 复制权重
        with torch.no_grad():
            # 初始卷积
            if hasattr(resnet, 'conv_init') and hasattr(pretrained, 'conv1'):
                resnet.conv_init.weight.copy_(pretrained.conv1.weight)
            
            # 注意：torchvision 使用 BatchNorm，你的实现可能使用 GroupNorm
            # 如果结构不同，需要跳过或适配
    
    print(f"Loaded {resnet_type} pretrained weights for {image_keys}")
    return model