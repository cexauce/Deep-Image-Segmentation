import torch
import cv2
import argparse as args
import numpy as np
#import pandas as pd
import os
import torch, torch.nn as nn, torch.utils.data as data, torchvision as tv, torch.nn.functional as F
import lightning.pytorch as pl
import argparse

from lightning.pytorch.loggers import WandbLogger
from tqdm import tqdm


from model import SegmentationModel # fix the import statement to import SegmentationModel from model.py
from torchvision.transforms import v2

from data_module import to_binary_mask, image_height, image_width


if __name__ == "__main__":
    print("==============\nLet's start\n==============\n")


    # Step 0: parse arguments
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", help="Number of epochs to train", type=int, default=1)
    parser.add_argument("--lr", help="Learning rate", type=float, default=3e-3)
    parser.add_argument("--batch_size", help="Batch size", type=int, default=16)
    parser.add_argument("--image_height", help="Image height", type=int, default=image_height)
    parser.add_argument("--image_width", help="Image width", type=int, default=image_width)
    parser.add_argument("--device", help="Device to use (cpu or cuda)", type=str, default="cpu")
    parser.add_argument("--encoder", help="Encoder to use", type=str, default="timm-efficientnet-b0")
    parser.add_argument("--run_id", help="Run ID", type=str, default="default")
    parser.add_argument("--wandb", help="Log the run to wandb", action="store_true")
    parser.add_argument("--seed", help="Seed of the train/validation split", type=int, default=42)
    parser.add_argument("--encoder_weights", help="Pretrained weights for the encoder", type=str, default='imagenet')

    args = parser.parse_args()


    #  Step 1 : Initialize model
    model = SegmentationModel(encoder =args.encoder, lr=args.lr, encoder_weights=args.encoder_weights)


    # prepare the data transforms
    img_transform = tv.transforms.Compose([
        tv.transforms.Resize((args.image_height, args.image_width)),
        tv.transforms.ToTensor(),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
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
    train, val = data.random_split(dataset, [train_size, nsamples - train_size],
                                   generator=torch.Generator().manual_seed(args.seed))

    # -------------------
    # Step 3: Train
    # -------------------
    # Only two files are written to ./logs/<run_id>/: last.ckpt and best.ckpt (lowest val_loss)
    log_dir = f"./logs/{args.run_id}"

    # enable_version_counter=False: overwrite the file instead of creating best-v1.ckpt, last-v1.ckpt...
    best_checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=log_dir, filename="best", monitor="val_loss", mode="min", save_top_k=1,
        enable_version_counter=False,
    )
    # Separate callback because save_last=True only updates last.ckpt when a new best is saved
    last_checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=log_dir, filename="last", save_top_k=1, every_n_epochs=1,
        enable_version_counter=False,
    )

    # Resume from the last checkpoint of this run if there is one
    last_checkpoint_path = f"{log_dir}/last.ckpt"
    if os.path.exists(last_checkpoint_path):
        print(f"Resuming from checkpoint: {last_checkpoint_path}")
    else:
        print("No existing checkpoint found, starting from scratch.")
        last_checkpoint_path = None

    # logger=False: no metrics.csv / hparams.yaml, only checkpoints
    logger = False
    if args.wandb:
        logger = WandbLogger(
            project="unet-oxford-pets",
            name=args.run_id,
            id=args.run_id,       # a resumed job continues the same curve
            save_dir="./logs",    # local files go to ./logs/wandb/, already ignored by git
            config=vars(args),    # saves lr, batch size, etc. with the run
        )
    trainer = pl.Trainer(max_epochs=args.epochs, logger=logger, callbacks=[best_checkpoint, last_checkpoint])
    trainer.fit(model, 
                data.DataLoader(train, batch_size=args.batch_size, num_workers=16),
                data.DataLoader(val, batch_size=args.batch_size, num_workers=16), 
                ckpt_path=last_checkpoint_path)
