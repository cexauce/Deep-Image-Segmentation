import torch
import cv2
import argparse as args
import numpy as np
import pandas as pd

import torch, torch.nn as nn, torch.utils.data as data, torchvision as tv, torch.nn.functional as F
import lightning.pytorch as pl



from tqdm import tqdm


from model import SegmentationModel


DEVICE = "cpu"

EPOCHS = 1
LR = 3e-3
BATCH_SIZE = 16
IMAGE_HEIGHT = 150
IMAGE_WIDTH = 200

def to_binary_mask(mask):
    # Convert mask to binary mask
    return (mask == 1).float()

if __name__ == "__main__":
    print("==============\nLet's start\n==============\n")


    #  Step 1 : Initialize model
    model = SegmentationModel()
    
    if DEVICE=="cuda":
      model.to(DEVICE)

    img_transform = tv.transforms.Compose([
        tv.transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        tv.transforms.ToTensor(),
        
    ])

    mask_transform = tv.transforms.Compose([
        tv.transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH), interpolation=tv.transforms.InterpolationMode.NEAREST),
        tv.transforms.PILToTensor(),
        to_binary_mask
    ])
    # Step 2: Define data
    # -------------------

    dataset = tv.datasets.OxfordIIITPet(".", download=True, target_types ="segmentation" ,transform=img_transform,
                                        target_transform=mask_transform)
    nsamples = len(dataset)
    print ("train+val : ", nsamples, "samples")
    print("img :" , dataset[0][0].shape)
    print("mask :" , dataset[0][1].shape)
    train_size = int(0.8 * nsamples)
    train, val = data.random_split(dataset, [train_size, nsamples - train_size])

    # -------------------
    # Step 3: Train
    # -------------------

    trainer = pl.Trainer(max_epochs=EPOCHS)
    trainer.fit(model, data.DataLoader(train, batch_size=BATCH_SIZE, num_workers=16), 
                data.DataLoader(val, batch_size=BATCH_SIZE, num_workers=16))
