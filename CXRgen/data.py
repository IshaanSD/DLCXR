import numpy as np
import pandas as pd
import pydicom
import os
import matplotlib.pyplot as plt
import random
from PIL import Image
import cv2
import pydicom
import torch
from torch.utils.data import Dataset

class ChestXrayDataset(Dataset):
    def __init__(self, train_df, img_dir, class2index, transform=None,
                 downsample_size=None, seed=42, cache=False, lazy_cache=False):
        """
        Args:
            train_df (pd.DataFrame): DataFrame with image_id and class_name columns.
            img_dir (str): Directory containing DICOM images.
            class2index (dict): Mapping from class name to index (0–13).
            transform (callable, optional): Transform to apply to image.
            downsample_size (int, optional): Number of samples to keep.
            seed (int): Random seed for reproducibility.
            cache (bool): If True, preloads all images into memory.
            lazy_cache (bool): If True, caches each image the first time it’s loaded.
        """
        self.train_df = train_df.copy()
        self.img_dir = img_dir
        self.class2index = class2index
        self.transform = transform
        self.cache = cache
        self.lazy_cache = lazy_cache

        if downsample_size is not None and downsample_size < len(self.train_df):
            random.seed(seed)
            self.train_df = self.train_df.sample(n=downsample_size, random_state=seed).reset_index(drop=True)

        self.cached_data = [None] * len(self.train_df) if lazy_cache else None

        if cache:
            print(f"Preloading {len(self.train_df)} images into memory...")
            self.cached_data = []
            for _, row in self.train_df.iterrows():
                image, context = self._load_sample(row)
                self.cached_data.append((image, context))
            print("✅ Preloading complete.")

    def __len__(self):
        return len(self.train_df)

    def _load_sample(self, row):
        image_id = row.image_id
        dcm_path = os.path.join(self.img_dir, f"{image_id}.dicom")
        dcm = pydicom.dcmread(dcm_path)

        # Normalize pixel values
        img = cv2.resize(dcm.pixel_array.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
        img = (img - np.min(img)) / (np.max(img) - np.min(img)) * 255.0
        img = Image.fromarray(img).convert("L")

        if self.transform:
            img = self.transform(img)
        else:
            img = torch.tensor(np.array(img), dtype=torch.float32).unsqueeze(0) / 255.0

        # Context (14 disease classes + 1 for sex)
        context = np.zeros(15, dtype=np.float32)
        if row.class_name != "No finding":
            context[self.class2index[row.class_name]] = 1
        context[-1] = 1 if getattr(dcm, "PatientSex", "M") == "F" else 0
        context = torch.tensor(context, dtype=torch.float32)

        return img, context

    def __getitem__(self, idx):
        if self.cached_data is not None:
            # full or lazy cache case
            if self.lazy_cache and self.cached_data[idx] is None:
                row = self.train_df.iloc[idx]
                self.cached_data[idx] = self._load_sample(row)
            return self.cached_data[idx]
        else:
            # normal load
            row = self.train_df.iloc[idx]
            return self._load_sample(row)