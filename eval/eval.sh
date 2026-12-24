
source ~/.bashrc
conda activate imgseg


python eval/eval.py \
    --checkpoint "logs/unet_pretrained/best.ckpt" \
    "$@"  # extra options override the ones above

