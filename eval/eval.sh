
source ~/.bashrc
conda activate imgseg


python eval/eval.py \
    --checkpoint "logs/unet_oxford_pets/best.ckpt" \
    "$@"  # extra options override the ones above

