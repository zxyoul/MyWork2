#!/bin/bash

# 设置显卡 ID
export CUDA_VISIBLE_DEVICES=0

WORK_DIR="/data/xiyan.zhao/work/LLaVA-NeXT"
SCRIPT_PATH="$WORK_DIR/work/baseline_emoset.py" 
RESULT_DIR="$WORK_DIR/result"

# echo "NEW_TEST_0"
# python3 $SCRIPT_PATH \
#     --output_file "$RESULT_DIR/NEW_TEST_0.jsonl" \
#     --ttt_steps 10 \
#     --init_noise 0.1 \
#     --inject_scale 0.2 \
#     --confidence_threshold 0.6 \
#     --num_latents 4 \
#     --lambda_align 0.0 \
#     --lambda_ortho 0.2

echo "baseline_emoset"
python3 $SCRIPT_PATH \
    --output_file "$RESULT_DIR/baseline_emoset_onlybox.jsonl" \
    --bboxes_json "/data/xiyan.zhao/work/dataset/EMOSET/test_havebox.json" \

# echo "EMOSET_TEST_0"
# python3 $SCRIPT_PATH \
#     --output_file "$RESULT_DIR/EMOSET_TEST_0.jsonl" \
#     --bboxes_json "/data/xiyan.zhao/work/dataset/EMOSET/test_havebox.json" \
#     --ttt_steps 10 \
#     --init_noise 0.1 \
#     --inject_scale 0.2 \
#     --confidence_threshold 0.8 \
#     --num_latents 4 \
#     --lambda_align 0.1 \
#     --lambda_ortho 0.2








