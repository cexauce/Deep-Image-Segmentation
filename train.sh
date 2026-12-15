
source ~/.bashrc
conda activate imgseg


python train.py \
    --data_dir "/content" \
    --csv_file "/content/Human-Segmentation-Dataset-master/train.csv" \
    --device "cuda" \
    --lr 3e-3 \
    --batch_size 16 \
    --image_size 320 \
    --encoder 'timm-efficientnet-b0' \
    --weights "imagenet"  # pretrained weights