import torch
import cv2
import argparse as args
import numpy as np
import pandas as pd

import torch, torch.nn as nn, torch.utils.data as data, torchvision as tv, torch.nn.functional as F
import lightning.pytorch as pl
import argparse


from tqdm import tqdm


from model import SegmentationModel


DEVICE = "cpu"

EPOCHS = 1
LR = 3e-3
BATCH_SIZE = 16
IMAGE_HEIGHT = 150
IMAGE_WIDTH = 200

# Convert mask to binary mask
def to_binary_mask(mask):
    # Oxford pet trimap: 1 = pet, 2 = background, 3 = border
    return (mask == 1).float()

if __name__ == "__main__":
    print("==============\nLet's start\n==============\n")


    # Step 0: parse arguments
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", help="Number of epochs to train", type=int, default=1)
    parser.add_argument("--lr", help="Learning rate", type=float, default=3e-3)
    parser.add_argument("--batch_size", help="Batch size", type=int, default=16)
    parser.add_argument("--image_height", help="Image height", type=int, default=150)
    parser.add_argument("--image_width", help="Image width", type=int, default=200)
    parser.add_argument("--device", help="Device to use (cpu or cuda)", type=str, default="cpu")
    parser.add_argument("--encoder", help="Encoder to use", type=str, default="timm-efficientnet-b0")
    args = parser.parse_args()


    #  Step 1 : Initialize model
    model = SegmentationModel(encoder =args.encoder, lr=args.lr)


    # prepare the data transforms
    img_transform = tv.transforms.Compose([
        tv.transforms.Resize((args.image_height, args.image_width)),
        tv.transforms.ToTensor(),
        
    ])

    mask_transform = tv.transforms.Compose([
        tv.transforms.Resize((args.image_height, args.image_width), interpolation=tv.transforms.InterpolationMode.NEAREST),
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

    trainer = pl.Trainer(max_epochs=args.epochs)
    trainer.fit(model, data.DataLoader(train, batch_size=args.batch_size, num_workers=16), 
                data.DataLoader(val, batch_size=args.batch_size, num_workers=16))
