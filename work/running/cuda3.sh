#!/bin/bash

# 设置显卡 ID
export CUDA_VISIBLE_DEVICES=3

WORK_DIR="/data/xiyan.zhao/work/LLaVA-NeXT"
SCRIPT_PATH="$WORK_DIR/work/work_emoset.py" 
RESULT_DIR="$WORK_DIR/result"


# echo "NEW_TEST_3"
# python3 $SCRIPT_PATH \
#     --output_file "$RESULT_DIR/NEW_TEST_3.jsonl" \
#     --ttt_steps 10 \
#     --init_noise 0.1 \
#     --inject_scale 0.2 \
#     --confidence_threshold 0.8 \
#     --num_latents 4 \
#     --lambda_align 0.1 \
#     --lambda_ortho 0.2

# echo "NEW_TEST"
# python3 $SCRIPT_PATH \
#     --output_file "$RESULT_DIR/NEW_TEST.jsonl" \
#     --ttt_steps 10 \
#     --init_noise 0.1 \
#     --inject_scale 0.2 \
#     --confidence_threshold 0.7 \
#     --lambda_align 1

# echo "baseline_emoset_havebox"
# python3 $SCRIPT_PATH \
#     --output_file "$RESULT_DIR/baseline_emoset_havebox.jsonl" \
#     --bboxes_json "/data/xiyan.zhao/work/dataset/EMOSET/test_havebox.json"

echo "EMOSET_TEST_3"
python3 $SCRIPT_PATH \
    --output_file "$RESULT_DIR/EMOSET_TEST_3.jsonl" \
    --bboxes_json "/data/xiyan.zhao/work/dataset/EMOSET/test_havebox.json" \
    --ttt_steps 10 \
    --init_noise 0.1 \
    --inject_scale 0.2 \
    --confidence_threshold 0.8 \
    --num_latents 4 \
    --lambda_align 0.0 \
    --lambda_ortho 0.2


