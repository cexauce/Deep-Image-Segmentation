
from torch.utils.data import Dataset
import albumentations as A

import torch
import cv2

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tqdm import tqdm

import helper

DATA_DIR = "/content"
CSV_FILE = "/content/Human-Segmentation-Dataset-master/train.csv"
DEVICE = "cuda"

EPOCHS = 25
LR= 3e-3
BATCH_SIZE = 16
IMAGE_SIZE = 320


def get_train_augs():
  return A.Compose([
      A.Resize(IMAGE_SIZE, IMAGE_SIZE),
      A.HorizontalFlip(p=0.5), # 50% chance
      A.VerticalFlip(p=0.5)    # 50% chance
  ])

def get_valid_augs():
  return A.Compose([
      A.Resize(IMAGE_SIZE, IMAGE_SIZE),

  ])

  # they return a dictionary {image :... , mask :  }



# create a dataset class
class SegmentationDataset(Dataset):

  def __init__(self, df, augmentations):
    self.df = df
    self.augmentations = augmentations
  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx] # dataframe row
    image_path = row.images  # get input filename
    mask_path = row.masks   # get mask filename

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # convert tot RGB

    #print("imag", image.shape)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    # resize image to be the same size as mask
    image = cv2.resize(image, (mask.shape[1], mask.shape[0]))

    mask = np.expand_dims(mask, axis=-1) # add an axis

    # apply augmentation on img input and mask
    if self.augmentations:
      data = self.augmentations(image=image, mask=mask)
      image = data["image"]
      mask = data["mask"]
      # height, widht, channel -> Channel, height, width
      # torch prefer channel first
      image = np.transpose(image, (2, 0, 1)).astype(np.float32)
      mask = np.transpose(mask, (2, 0, 1)).astype(np.float32)


      # to torch tensor, normalize
      image = torch.Tensor(image) / 255.0
      mask = torch.round(torch.Tensor(mask) / 255.0) # to [0..1]

      return image, mask
