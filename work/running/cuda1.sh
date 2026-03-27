#!/bin/bash

# 设置显卡 ID
export CUDA_VISIBLE_DEVICES=1

WORK_DIR="/data/xiyan.zhao/work/LLaVA-NeXT"
SCRIPT_PATH="$WORK_DIR/work/work.py" 
RESULT_DIR="$WORK_DIR/result"

echo "========== Starting GAP Experiments =========="

echo "NEW_TEST_1"
python3 $SCRIPT_PATH \
    --output_file "$RESULT_DIR/NEW_TEST_1.jsonl" \
    --ttt_steps 8 \
    --init_noise 0.05 \
    --inject_scale 0.5 \
    --confidence_threshold 0.8 \
    --num_latents 8 \
    --lambda_align 0.1

# echo "NEW_TEST"
# python3 $SCRIPT_PATH \
#     --output_file "$RESULT_DIR/NEW_TEST.jsonl" \
#     --ttt_steps 10 \
#     --init_noise 0.1 \
#     --inject_scale 0.2 \
#     --confidence_threshold 0.7 \
#     --lambda_align 1


