import numpy as np
import pandas as pd
import pydicom
import os
import matplotlib.pyplot as plt
import random
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader

from models.context_unet import ContextUnet
from data import ChestXrayDataset
from train import train_diffusion

filepath = "/kaggle/input/vinbigdata-chest-xray-abnormalities-detection/test/83caa8a85e03606cf57e49147d7ac569.dicom"
dcm = pydicom.dcmread(filepath)

def preprocess_image(image_id):
    path = f"/kaggle/input/vinbigdata-chest-xray-abnormalities-detection/train/{image_id}.dicom"
    dcm = pydicom.dcmread(path)
    img = cv2.resize(dcm.pixel_array.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    img -= img.min()
    img /= img.max()
    img = (img*255).astype(np.uint8)
    return img, dcm

train_df = pd.read_csv("/kaggle/input/vinbigdata-chest-xray-abnormalities-detection/train.csv")

fig,axs = plt.subplots(3,15, figsize=(4*15,4*3))
for class_i,(class_name,group) in enumerate(train_df.groupby('class_name')):
    for i in range(3):
        image_id = group.image_id.iloc[i]
        img, dcm = preprocess_image(image_id)
        ax = axs[i][class_i]
        ax.imshow(img, cmap='gray')
        ax.axis('off')
        ax.set_title(f"{class_name} [{dcm.PatientSex}] (N={len(group)})")
fig.savefig("out/example_conditions")


timesteps = 500
beta_start = 1e-4
beta_end = 0.02
device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

# Linear beta schedule
beta = torch.linspace(beta_start, beta_end, timesteps).to(device)
alpha = 1 - beta
alpha_cum = torch.cumprod(alpha, dim=0)

# -------------------------------
# Setup dataset & dataloader
# -------------------------------
train_df_path = "/kaggle/input/vinbigdata-chest-xray-abnormalities-detection/train.csv"
class2index = {c:i for i,c in enumerate(set(pd.read_csv(train_df_path).class_name.values) - {'No finding'})}

dataset = ChestXrayDataset(
    train_df=train_df,
    img_dir="/kaggle/input/vinbigdata-chest-xray-abnormalities-detection/train",
    class2index=class2index,
    downsample_size=100,  # optional
    lazy_cache=True
)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=2)


model = ContextUnet()
train_diffusion(model, dataloader, n_epoch=10, lr=1e-3)