from torch import nn
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import DiceLoss

import torch, torch.nn as nn, torch.utils.data as data, torchvision as tv, torch.nn.functional as F
#import lightning as L
import lightning.pytorch as pl




LR = 3e-3

ENCODER = 'timm-efficientnet-b0'  # Backbone Architecture  5.3 M parameters
WEIGHTS = "imagenet"  # pretrained weights


# ligthning version
class SegmentationModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        # specify backbone
        self.dnn = smp.Unet(
        encoder_name=ENCODER,
        encoder_weights=None, # random initialization
        in_channels=3,
        classes=1,  # binary mask
        activation=None,
    )

    def forward(self, images, masks=None):
        # predict the mask
        logits = self.dnn(images)
        
        return logits

    def training_step(self, batch, batch_idx):
        
        images, masks = batch
        masks = (masks == 1).float()  # convert to binary mask
        logits = self(images)
        #print("logits :", logits.dtype) # torch.Size([1, 1, 150, 200])
        #print("masks :", masks.dtype) # torch.Size([1])
        
        dice = DiceLoss(mode='binary')(logits, masks)
        bce = nn.BCEWithLogitsLoss()(logits, masks)
        loss = dice + bce

        self.log("train_loss", loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        images, masks = batch
        masks = (masks == 1).float()  # convert to binary mask
        logits = self(images)
        #print("logits :", logits.dtype) # torch.Size([1, 1, 150, 200])
        #print("masks :", masks.dtype) # torch.Size([1])
        
        dice = DiceLoss(mode='binary')(logits, masks)
        bce = nn.BCEWithLogitsLoss()(logits, masks)
        loss = dice + bce

        self.log("val_loss", loss)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=LR)
        return optimizer