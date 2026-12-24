# Deep Image Segmentation

Pet segmentation on the [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) dataset with a U-Net, trained with PyTorch Lightning.

For every pixel of an image, the model predicts whether it belongs to the pet or to the background.

## Results

Mean per-image IoU on the 3,669 test images:

| Run | Training | Test IoU |
|---|---|---|
| `unet_pretrained` | 50 epochs, best validation loss | **0.8532** |
| `unet_oxford_pets` | 50 epochs, best validation loss | **0.737** |

## Method

- **Data:** the dataset's trimaps are turned into binary masks: pet = 1, background and border = 0. Images and masks are resized to 150 × 200. Training uses the `trainval` split (3,680 images), split at random into 80% training and 20% validation. Evaluation uses the `test` split.
- **Model:** a U-Net from [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) with a `timm-efficientnet-b0` encoder, initialised at random, with one output channel.
- **Training:** loss = Dice + binary cross-entropy, Adam optimizer. The checkpoint with the lowest validation loss is kept.
- **Metric:** the predicted mask is the pixels whose logit is above 0 (probability above 0.5). The IoU (intersection over union) is computed for each test image and averaged.

## Setup

```bash
conda create -n imgseg python=3.13
conda activate imgseg
pip install -r requirements.txt
```

`requirements.txt` installs PyTorch built for CUDA 12.6. For another CUDA version or for CPU only, change the `--extra-index-url` line at the top of the file.

The dataset (about 800 MB) is downloaded to `./oxford-iiit-pet/` the first time you run training or evaluation.

## Training

Run from the project root:

```bash
bash train.sh --run_id my_run
```

`train.sh` trains for 50 epochs with a learning rate of 1e-3 and a batch size of 16. Options added after the script name override these defaults.

| Option | Default in `train.sh` | Description |
|---|---|---|
| `--run_id` | `oxford_pets` | Name of the run, and of its folder in `logs/` |
| `--epochs` | `50` | Number of epochs |
| `--lr` | `1e-3` | Learning rate |
| `--batch_size` | `16` | Batch size |
| `--encoder` | `timm-efficientnet-b0` | Any encoder supported by segmentation_models_pytorch |
| `--image_height`, `--image_width` | `150`, `200` | Input size |
| `--wandb` | off | Log the losses to [Weights & Biases](https://wandb.ai) (run `wandb login` first) |
| `--seed` | 42 | Seed of the train-validation split |
| `--encoder_weights` | `imagenet` | Pretrained weights for the encoder |


Checkpoints are written to `logs/<run_id>/`:

- `best.ckpt`: the epoch with the lowest validation loss.
- `last.ckpt`: the latest epoch.

If `logs/<run_id>/last.ckpt` already exists, training resumes from it. Use a new `--run_id` to start from scratch.

## Evaluation

```bash
bash eval/eval.sh --checkpoint logs/my_run/best.ckpt
```

The results are written to `eval/results/<run_id>/`:

- `average_iou.txt`: the mean IoU on the test set.
- `pred_<i>.png` and `mask_<i>.png`: the predicted and true masks of test image `i`. White is the pet, black is the background.

If the model was trained with another encoder, pass `--encoder` as well. Evaluation resizes images to the size set in `data_module.py`, so update that file if you trained at a different size.

## Project layout

```
├── model.py           U-Net LightningModule: model, loss, optimizer
├── data_module.py     Image size and trimap-to-binary-mask conversion
├── train.py           Training script
├── train.sh           Training with the default settings
├── eval/
│   ├── eval.py        Evaluation on the test set
│   └── eval.sh        Evaluation with the default checkpoint
├── torch_demo.ipynb   First prototype in plain PyTorch on another dataset (needs packages not in requirements.txt)
└── requirements.txt
```
