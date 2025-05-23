import os
import pickle as pkl
import requests
from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt

import imageio
import torch
import numpy as np
import wandb
from torch.nn.functional import one_hot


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
        axes[i].text(10, 30, str(idx), color='white', fontsize=12,
                     bbox=dict(facecolor='black', alpha=0.7))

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
    batch = defaultdict(list)

    if isinstance(offline_batch, dict):
        offline_batch = {k: v for k, v in offline_batch.items()}
    if isinstance(online_batch, dict):
        online_batch = {k: v for k, v in online_batch.items()}

    for k, v in offline_batch.items():
        if isinstance(v, dict):
            batch[k] = concat_batches(offline_batch[k], online_batch[k], axis=axis)
        else:
            batch[k] = torch.cat((offline_batch[k], online_batch[k]), dim=axis)

    return batch

def load_recorded_video(video_path: str):
    video = imageio.mimread(video_path, memtest=False)
    video = np.array(video).transpose((0, 3, 1, 2))  # (T, C, H, W)
    assert video.shape[1] == 3, "Numpy array should be (T, C, H, W)"
    return wandb.Video(video, fps=20)

def _unpack(batch):
    """
    Helps to minimize CPU to GPU transfer.
    Assuming that if next_observation is missing, it's combined with observation:
    """
    observations = batch["observations"]
    next_observations = batch["next_observations"]

    for pixel_key in observations.keys():
        if pixel_key not in next_observations:
            obs_pixels = observations[pixel_key][:, :-1, ...]
            next_obs_pixels = observations[pixel_key][:, 1:, ...]

            new_obs = observations.copy()
            new_obs[pixel_key] = obs_pixels

            new_next_obs = next_observations.copy()
            new_next_obs[pixel_key] = next_obs_pixels

            batch = batch.copy()
            batch["observations"] = new_obs
            batch["next_observations"] = new_next_obs

    return batch
