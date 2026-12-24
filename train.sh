
source ~/.bashrc
conda activate imgseg


python train.py \
    --epochs 50 \
    --lr 1e-3 \
    --batch_size 16 \
    --image_height 150 \
    --image_width 200 \
    --device "cuda" \
    --encoder 'timm-efficientnet-b0' \
    --encoder_weights 'imagenet' \
    --run_id oxford_pets_pretrained_imagenet \
    "$@"  # extra options override the ones above
