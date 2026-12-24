from torch import nn
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import DiceLoss

import torch, torch.nn as nn, torch.utils.data as data, torchvision as tv, torch.nn.functional as F
#import lightning as L
import lightning.pytorch as pl







class SegmentationModel(pl.LightningModule):
    def __init__(self, encoder="timm-efficientnet-b0", lr=1e-3, encoder_weights="imagenet"):
        super().__init__()
        self.lr = lr
        self.encoder = encoder
        # specify backbone
        self.dnn = smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,  # binary mask
        activation=None,
    )
        # The U-Net only uses the encoder's feature stages. timm-efficientnet encoders keep
        # their classification head (conv_head, bn2), whose weights never get a gradient,
        # which makes DDP fail with "parameters that were not used in producing the loss".
        for name in ("conv_head", "bn2"):
            if hasattr(self.dnn.encoder, name):
                delattr(self.dnn.encoder, name)

    def forward(self, images, masks=None):
        # predict the mask
        logits = self.dnn(images)
        
        return logits

    def training_step(self, batch, batch_idx):
        
        images, masks = batch
        
        logits = self(images)
        #print("logits :", logits.dtype) # torch.Size([1, 1, 150, 200])
        #print("masks :", masks.dtype) # torch.Size([1])
        
        dice = DiceLoss(mode='binary')(logits, masks)  # check it's in [0, 1]
        bce = nn.BCEWithLogitsLoss()(logits, masks)
        loss = dice + bce

        self.log("train_loss", loss, on_step=False, on_epoch=True, sync_dist=True)  # average over GPUs and per epoch
        return loss
    
    def validation_step(self, batch, batch_idx):
        images, masks = batch
        
        logits = self(images)
        #print("logits :", logits.dtype) # torch.Size([1, 1, 150, 200])
        #print("masks :", masks.dtype) # torch.Size([1])
        
        dice = DiceLoss(mode='binary')(logits, masks)
        bce = nn.BCEWithLogitsLoss()(logits, masks)
        loss = dice + bce

        self.log("val_loss", loss, sync_dist=True)  # average over GPUs, used to pick the best checkpoint
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer