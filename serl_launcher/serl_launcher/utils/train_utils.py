import os
import pickle as pkl
from cmath import pi
from collections import defaultdict

import imageio
import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
import wandb
from tqdm import tqdm


def ask_for_frame(images_dict):
    # Create a new figure
    fig, axes = plt.subplots(5, 5, figsize=(15, 20))

    # Flatten the axes array for easier indexing
    axes = axes.flatten()
    for i, (idx, img) in enumerate(images_dict.items()):
        # Display the image
        axes[i].imshow(img)

        # Remove axis ticks
        axes[i].set_xticks([])
        axes[i].set_yticks([])

        # Overlay the index number
        axes[i].text(
            10,
            30,
            str(idx),
            color="white",
            fontsize=12,
            bbox=dict(facecolor="black", alpha=0.7),
        )

    plt.tight_layout()
    plt.show(block=False)

    while True:
        try:
            first_success = int(input("First success frame number: "))
            assert first_success in images_dict.keys()
            break
        except:
            continue

    plt.close(fig)

    return first_success


def concat_batches(offline_batch, online_batch, axis=1):
    """
    Recursively concatenate two nested dictionaries of tensors along a given axis.

    Args:
        offline_batch (dict): First batch (nested dict of tensors)
        online_batch (dict): Second batch (same structure as offline_batch)
        axis (int): Axis along which to concatenate

    Returns:
        dict: New nested dict with concatenated tensors
    """
    batch = {}

    # 如果输入是 FrozenDict（比如从 Flax 迁移过来），先转为 dict
    if hasattr(offline_batch, "unfreeze"):
        offline_batch = offline_batch.unfreeze()
    if hasattr(online_batch, "unfreeze"):
        online_batch = online_batch.unfreeze()

    for k in offline_batch:
        v_off = offline_batch[k]
        v_on = online_batch[k]

        if isinstance(v_off, dict):
            # 递归处理嵌套字典
            batch[k] = concat_batches(v_off, v_on, axis=axis)
        else:
            # 假设是 torch.Tensor 或可拼接对象
            batch[k] = torch.cat((v_off, v_on), dim=axis)

    return batch  # 返回普通 dict，PyTorch 中无需 freeze


def _unpack(batch):
    """
    Helps to minimize CPU to GPU transfer.
    Assuming that if next_observation is missing, it's combined with observation:

    :param batch: a batch of data from the replay buffer, a dataset dict
    :return: a batch of unpacked data, a dataset dict
    """

    for pixel_key in batch["observations"].keys():
        if pixel_key not in batch["next_observations"]:
            obs_pixels = batch["observations"][pixel_key][:, :-1, ...]
            next_obs_pixels = batch["observations"][pixel_key][:, 1:, ...]

            batch["observations"].update({pixel_key: obs_pixels})
            batch["next_observations"][pixel_key] = next_obs_pixels

    return batch
