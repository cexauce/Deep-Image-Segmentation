import argparse
import os
import sys

import cv2
import torch
import torch.utils.data as data
import torchvision as tv
from tqdm import tqdm
from torchvision.transforms import v2

sys.path.append(".")  # run from the project root: python eval/eval.py
from model import SegmentationModel
from data_module import to_binary_mask, image_height, image_width

if __name__ == "__main__":
    print("==============\nLet's start\n==============\n")


    # Step 0: parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="Path to the model checkpoint", type=str, default="logs/oxford_pets_unet/best.ckpt")
    parser.add_argument("--encoder", help="Encoder the checkpoint was trained with", type=str, default="timm-efficientnet-b0")
    parser.add_argument("--batch_size", help="Batch size", type=int, default=16)
    parser.add_argument("--num_workers", help="Number of data loading workers", type=int, default=4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"


    #  Step 1 : Load pretrained model
    model = SegmentationModel.load_from_checkpoint(args.checkpoint, map_location=device, encoder=args.encoder)
    model.to(device)
    model.eval()
    print("==============\nModel loaded from checkpoint: ", args.checkpoint, "\n==============\n")

    # prepare the data transforms (same as in train.py)
    img_transform = tv.transforms.Compose([
        tv.transforms.Resize((image_height, image_width)),
        tv.transforms.ToTensor(),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # for imagenet pretraining
    ])

    mask_transform = tv.transforms.Compose([
        tv.transforms.Resize((image_height, image_width), interpolation=tv.transforms.InterpolationMode.NEAREST),
        tv.transforms.PILToTensor(),
        to_binary_mask
    ])

    # Step 2: Define data
    # -------------------
    dataset = tv.datasets.OxfordIIITPet(".", split="test", download=True, target_types="segmentation", transform=img_transform,
                                        target_transform=mask_transform)
    nsamples = len(dataset)
    print("test: ", nsamples, "samples")

    # shuffle=False: pred_<i>.png and mask_<i>.png correspond to dataset[i]
    loader = data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # logs/<run_id>/best.ckpt -> <run_id>
    run_id = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
    results_dir = f"eval/results/{run_id}"
    os.makedirs(results_dir, exist_ok=True)
    print("results_dir :", results_dir)

    # -------------------
    # Step 3: perform inference on the test set by batch
    # -------------------
    total_iou = 0.0
    index = 0

    for imgs, masks in tqdm(loader, desc="Evaluating"):
        with torch.no_grad():
            logits = model(imgs.to(device))

        # The model has a single output channel: logit > 0 is the same as sigmoid(logit) > 0.5
        preds = (logits > 0).cpu()  # (B, 1, H, W)
        masks = masks.bool()

        # IoU of each image in the batch
        intersection = (preds & masks).sum(dim=(1, 2, 3))
        union = (preds | masks).sum(dim=(1, 2, 3))
        # an empty prediction on an empty mask is a perfect match
        iou = torch.where(union > 0, intersection / union.clamp(min=1), 1.0)
        total_iou += iou.sum().item()

        # save the predictions and masks to disk (0 = background, 255 = pet)
        for pred, mask in zip(preds, masks):
            cv2.imwrite(f"{results_dir}/pred_{index}.png", pred[0].byte().numpy() * 255)
            cv2.imwrite(f"{results_dir}/mask_{index}.png", mask[0].byte().numpy() * 255)
            index += 1

    # mean of the per-image IoUs
    average_iou = total_iou / nsamples
    print(f"Average IoU: {average_iou:.4f}")

    # write the average IoU to a text file
    with open(f"{results_dir}/average_iou.txt", "w") as f:
        f.write(f"Average IoU: {average_iou:.4f}\n")
