
source ~/.bashrc
conda activate imgseg


python train.py \
    --epochs 1 \
    --lr 3e-3 \
    --batch_size 16 \
    --image_height 150 \
    --image_width 200 \
    --device "cuda" \
    --encoder 'timm-efficientnet-b0' \
    --run_id oxford_pets \
