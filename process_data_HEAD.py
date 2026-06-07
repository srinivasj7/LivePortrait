# coding: utf-8

"""
Keypoint extraction over an arbitrary video directory tree.

Adapted from `process_data_MEAD.py` in:
    LivePortrait-AudioDriven by Hekenye
    https://github.com/Hekenye/LivePortrait-AudioDriven
    Licensed under the MIT License
    Copyright (c) 2024 Kuaishou Visual Generation and Interaction Center

Changes from the original: removes the subject/emotion/angle filtering and the
paired-audio requirement, walks any directory depth, mirrors the input folder
structure into the output, adds resumability and streaming mean/std statistics,
and forces offline mode (no telemetry / no network).
"""

import argparse
import os
# Disable anonymous telemetry/analytics and force offline mode (no data leaves this machine).
# MUST be set before importing huggingface/torch/insightface.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import os.path as osp
import glob
import yaml
import torch
from typing import List, Optional
from torchvision import transforms
from decord import VideoReader
from tqdm import tqdm

from src.utils.rprint import rlog as log
from src.modules.motion_extractor import MotionExtractor
from src.config.crop_config import CropConfig
from src.utils.cropper import Cropper


VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


class Processor:
    """Extract LivePortrait expression-keypoint sequences from every video found
    (recursively) under a dataset root, mirroring the input folder structure into
    the output. Unlike process_data_MEAD.py this imposes no subject/emotion/angle
    filtering and does not require paired audio."""

    def __init__(
        self,
        root_path: str,
        liveportrait_modules_config: str,
        motion_extractor_path: str,
        image_size: int = 256,
        device: str = "cuda",
    ):
        self.root_path = osp.abspath(osp.expanduser(root_path))

        # collect every video under root_path (recursive, any depth)
        video_paths = []
        for ext in VIDEO_EXTS:
            video_paths.extend(glob.glob(osp.join(self.root_path, "**", "*" + ext), recursive=True))
        self.video_paths = sorted(video_paths)
        log(f"Dataset root: {self.root_path}")
        log(f"Found {len(self.video_paths)} video(s) to process")

        self.image_size = image_size
        self.image_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((image_size, image_size))
        ])

        # init motion extractor
        with open(liveportrait_modules_config, 'r') as f:
            model_cfg = yaml.safe_load(f)['model_params']['motion_extractor_params']
        self.motion_extractor = MotionExtractor(**model_cfg).to(device)
        self.motion_extractor.load_state_dict(
            torch.load(motion_extractor_path, map_location='cpu', weights_only=True)
        )
        self.motion_extractor.eval()
        self.device = device

        # init cropper (face detection + alignment)
        self.cropper = Cropper(crop_cfg=CropConfig(dsize=image_size))

    def _out_path(self, output_dir: str, video_path: str) -> str:
        """Mirror the input structure into output_dir, placing the keypoint tensor
        under a `kp_sequences` subfolder next to where the clip lived.

        e.g. <root>/front/angry/level_1/001.mp4
          -> <out>/front/angry/level_1/kp_sequences/001.pt
        """
        rel = osp.relpath(video_path, self.root_path)
        rel_dir = osp.dirname(rel)
        stem = osp.splitext(osp.basename(rel))[0]
        out_subdir = osp.join(output_dir, rel_dir, "kp_sequences")
        return osp.join(out_subdir, stem + ".pt")

    def process_video(self, video_path: str) -> Optional[torch.Tensor]:
        """Extract per-frame expression deltas from a single video."""
        vr = VideoReader(video_path)
        frames = [vr[i].asnumpy() for i in range(len(vr))]
        if not frames:
            log(f"No frames in video: {video_path}")
            return None

        # crop face region across frames
        ret_d = self.cropper.crop_driving_video(frames, dsize=self.image_size)
        crop_lst = ret_d.get("frame_crop_lst", [])
        if not crop_lst:
            log(f"No face detected in video: {video_path}")
            return None

        tensor_input = torch.stack(
            [self.image_transform(c) for c in crop_lst], dim=0
        ).to(self.device)

        batch_size = 160
        keypoints_deltas = []
        for i in range(0, len(tensor_input), batch_size):
            batch = tensor_input[i:i + batch_size]
            output = self.motion_extractor(batch)
            keypoints_deltas.append(output["exp"])

        return torch.cat(keypoints_deltas, dim=0)

    @torch.inference_mode()
    def run(self, output_dir: str, overwrite: bool = False):
        os.makedirs(output_dir, exist_ok=True)

        # streaming statistics (avoid holding every clip's tensor in memory)
        stat_sum = None
        stat_sumsq = None
        stat_count = 0

        processed, skipped, failed = 0, 0, 0

        for video_path in tqdm(self.video_paths, desc="Processing videos"):
            try:
                out_path = self._out_path(output_dir, video_path)

                if osp.exists(out_path) and not overwrite:
                    # already done: load it so statistics stay complete on resume
                    keypoints_deltas = torch.load(out_path, map_location="cpu", weights_only=True)
                    skipped += 1
                else:
                    keypoints_deltas = self.process_video(video_path)
                    if keypoints_deltas is None:
                        failed += 1
                        continue
                    keypoints_deltas = keypoints_deltas.cpu()
                    os.makedirs(osp.dirname(out_path), exist_ok=True)
                    torch.save(keypoints_deltas, out_path)
                    processed += 1

                # accumulate stats
                kp = keypoints_deltas.reshape(keypoints_deltas.shape[0], -1).double()
                if stat_sum is None:
                    stat_sum = torch.zeros(kp.shape[1], dtype=torch.float64)
                    stat_sumsq = torch.zeros(kp.shape[1], dtype=torch.float64)
                stat_sum += kp.sum(dim=0)
                stat_sumsq += (kp * kp).sum(dim=0)
                stat_count += kp.shape[0]

            except Exception as e:
                failed += 1
                log(f"Error processing {video_path}: {e}")
                continue

        # mean / std over all frames of all videos
        if stat_count > 0:
            mean = stat_sum / stat_count
            var = (stat_sumsq / stat_count) - mean * mean
            std = var.clamp_min(0).sqrt()
            torch.save({"mean": mean.float(), "std": std.float()}, osp.join(output_dir, "statistic.pt"))

        log(f"Done. processed={processed}, skipped(existing)={skipped}, "
            f"failed/no-face={failed}, total={len(self.video_paths)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract LivePortrait expression keypoints from all videos in a directory tree (no audio required).")
    parser.add_argument("--dataset_path", type=str, required=True, help="Root directory to scan recursively for videos.")
    parser.add_argument("--output_path", type=str, default="./data/processed_HEAD", help="Where to save the keypoint sequences.")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu.")
    parser.add_argument("--image_size", type=int, default=256, help="Crop/resize size fed to the motion extractor.")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess videos even if their .pt already exists.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    liveportrait_modules_config = "./src/config/models.yaml"
    motion_extractor_path = "./pretrained_weights/liveportrait/base_models/motion_extractor.pth"

    runner = Processor(
        args.dataset_path,
        liveportrait_modules_config,
        motion_extractor_path,
        image_size=args.image_size,
        device=args.device,
    )
    runner.run(output_dir=args.output_path, overwrite=args.overwrite)
