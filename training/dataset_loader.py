import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset


class WLASLDataset(Dataset):

    def __init__(self, frame_dir, keypoint_dir, manifest=None, split=None, labels=None, load_frames=True):

        self.frame_dir = frame_dir
        self.keypoint_dir = keypoint_dir
        self.load_frames = load_frames

        if manifest:
            with open(manifest, encoding="utf-8") as handle:
                split_data = json.load(handle)
            self.labels = labels or split_data["labels"]
            selected = split_data[split] if split else split_data["samples"]
            self.samples = []
            for item in selected:
                label_idx = self.labels.index(item["label"])
                frame_path = os.path.join(frame_dir, item["label"], item["video_id"] + ".pt")
                kp_path = os.path.join(keypoint_dir, item["label"], item["video_id"] + ".npy")
                if os.path.isfile(frame_path) and os.path.isfile(kp_path):
                    self.samples.append((frame_path, kp_path, label_idx))
            print(f"Loaded {len(self.samples)} {split or ''} samples from manifest")
            return

        self.labels = sorted(
            name for name in os.listdir(frame_dir)
            if os.path.isdir(os.path.join(frame_dir, name))
        )
        self.samples = []

        for label_idx, label in enumerate(self.labels):

            label_path = os.path.join(frame_dir, label)

            if not os.path.isdir(label_path):
                continue

            files = os.listdir(label_path)

            for f in files:

                if not f.endswith(".pt"):
                    continue

                frame_path = os.path.join(label_path, f)

                kp_file = f.replace(".pt", ".npy")
                kp_path = os.path.join(keypoint_dir, label, kp_file)

                if os.path.exists(kp_path):
                    self.samples.append((frame_path, kp_path, label_idx))

        print("Total samples:", len(self.samples))


    def __len__(self):
        return len(self.samples)


    def __getitem__(self, idx):

        frame_path, kp_path, label = self.samples[idx]

        target_frames = 8

        # Pose-only experiments do not need to load the cached RGB frame tensors.
        if self.load_frames:
            frames = torch.load(frame_path, map_location="cpu", weights_only=True)
            num_frames = frames.shape[0]

            if num_frames >= target_frames:
                indices = np.linspace(0, num_frames - 1, target_frames).astype(int)
                frames = frames[indices]
            else:
                pad = frames[-1:].repeat(target_frames - num_frames, 1, 1, 1)
                frames = torch.cat([frames, pad], dim=0)
        else:
            frames = torch.empty(0, dtype=torch.float32)


        # -------- LOAD KEYPOINTS --------
        keypoints = np.load(kp_path)

        kp_frames = keypoints.shape[0]

        if kp_frames >= target_frames:

            indices = np.linspace(
                0,
                kp_frames - 1,
                target_frames
            ).astype(int)

            keypoints = keypoints[indices]

        else:

            pad = np.repeat(
                keypoints[-1:],
                target_frames - kp_frames,
                axis=0
            )

            keypoints = np.concatenate(
                [keypoints, pad],
                axis=0
            )

        keypoints = torch.tensor(keypoints).float()

        return frames, keypoints, label
