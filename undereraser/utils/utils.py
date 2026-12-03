import inspect
import os

import cv2
import imageio
import numpy as np
import torch
import torchvision
from einops import rearrange
from PIL import Image


def filter_kwargs(cls, kwargs):
    signature = inspect.signature(cls.__init__)
    valid_params = set(signature.parameters) - {"self", "cls"}
    return {key: value for key, value in kwargs.items() if key in valid_params}


def save_videos_grid(videos: torch.Tensor, path: str, n_rows=6, fps=12):
    videos = rearrange(videos, "b c t h w -> t b c h w")
    outputs = []
    for frame in videos:
        frame = torchvision.utils.make_grid(frame, nrow=n_rows)
        frame = frame.transpose(0, 1).transpose(1, 2).squeeze(-1)
        frame = (frame * 255).numpy().astype(np.uint8)
        outputs.append(Image.fromarray(frame))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.mimsave(path, outputs, fps=fps)


def _read_video_frames(path, sample_size, fps, grayscale=False):
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"Failed to open video: {path}")

    original_fps = capture.get(cv2.CAP_PROP_FPS)
    frame_skip = 1 if fps is None else max(1, int(original_fps // fps))
    frames = []
    frame_index = 0

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame_index % frame_skip == 0:
                frame = cv2.resize(frame, (sample_size[1], sample_size[0]))
                conversion = cv2.COLOR_BGR2GRAY if grayscale else cv2.COLOR_BGR2RGB
                frames.append(cv2.cvtColor(frame, conversion))
            frame_index += 1
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"No decodable frames found in video: {path}")
    return frames


def _masked_frames_to_pil(video, mask):
    masked_video = video * mask.repeat(1, 3, 1, 1, 1)
    frames = masked_video.squeeze(0).permute(1, 0, 2, 3)
    return [
        Image.fromarray((frame.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        for frame in frames
    ]


def get_video_and_mask2(input_video_path, video_length, sample_size, fps=None, input_mask_path=None):
    if video_length < 1:
        raise ValueError(f"`video_length` must be positive, but got {video_length}.")
    if input_video_path is None or input_mask_path is None:
        raise ValueError("Both `input_video_path` and `input_mask_path` are required.")

    input_video = (
        _read_video_frames(input_video_path, sample_size, fps)
        if isinstance(input_video_path, str)
        else input_video_path
    )
    mask_frames = (
        _read_video_frames(input_mask_path, sample_size, fps, grayscale=True)
        if isinstance(input_mask_path, str)
        else input_mask_path
    )

    video_frame_count = len(input_video)
    mask_frame_count = len(mask_frames)
    if video_frame_count < video_length or mask_frame_count < video_length:
        raise ValueError(
            f"Expected at least {video_length} frames, but found {video_frame_count} video frames "
            f"and {mask_frame_count} mask frames for {input_video_path} and {input_mask_path}."
        )

    input_video = np.asarray(input_video[:video_length])
    mask = np.asarray(mask_frames[:video_length])
    if input_video.shape[0] != mask.shape[0] or input_video.shape[1:3] != mask.shape[1:3]:
        raise ValueError(
            "Decoded video and mask shapes do not match: "
            f"video={input_video.shape}, mask={mask.shape}."
        )

    input_video_tensor = torch.from_numpy(input_video).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
    mask = np.where(mask < 240, 0, 1).astype(np.uint8)
    input_mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()

    clip_image_bg = _masked_frames_to_pil(input_video_tensor, 1.0 - input_mask_tensor)
    clip_image_fg = _masked_frames_to_pil(input_video_tensor, input_mask_tensor)
    return input_video_tensor, input_mask_tensor, clip_image_bg, clip_image_fg
