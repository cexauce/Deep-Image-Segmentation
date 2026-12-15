

from model import SegmentationModel
from dataloader import SegmentationDataset

DATA_DIR = "/content"
CSV_FILE = "/content/Human-Segmentation-Dataset-master/train.csv"
DEVICE = "cuda"

EPOCHS = 25
LR= 3e-3
BATCH_SIZE = 16
IMAGE_SIZE = 320

ENCODER = 'timm-efficientnet-b0'  # Backbone Architecture  5.3 M parameters
WEIGHTS = "imagenet"  # pretrained weights