#!/bin/bash

# 设置显卡 ID
export CUDA_VISIBLE_DEVICES=0

WORK_DIR="/data/xiyan.zhao/work/LLaVA-NeXT"
SCRIPT_PATH="$WORK_DIR/work/work.py" 
RESULT_DIR="$WORK_DIR/debug"

echo "========== Starting Debug =========="

echo "Debuging"
python3 $SCRIPT_PATH \
    --output_file "$RESULT_DIR/debug.jsonl" \
    --ttt_steps 10 \
    --init_noise 0.1 \
    --inject_scale 0.2 \
    --confidence_threshold 0.5 \
    --lambda_align 1
