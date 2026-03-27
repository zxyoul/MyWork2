import argparse
from .constants import DEBUG_MODE


def parse_args():
    parser = argparse.ArgumentParser(description="HECO TTT Evaluation")

    # --- 基础路径配置 ---
    parser.add_argument("--csv_path", type=str, default="/data/xiyan.zhao/work/dataset/HECO/HECO_Labels_with_split.csv", help="Label CSV path")
    parser.add_argument("--image_root", type=str, default="/data/xiyan.zhao/work/dataset/HECO/Data", help="Image folder")
    parser.add_argument("--model_path", type=str, default="/data/xiyan.zhao/work/model/llava-onevision", help="LLaVA Model path")
    parser.add_argument("--vision_tower_path", type=str, default="/data/xiyan.zhao/work/model/siglip-so400m-patch14-384/", help="SigLIP path")
    parser.add_argument("--output_file", type=str, default="result/default.jsonl", help="Output JSONL path")

    parser.add_argument("--test_json", type=str, default="/data/xiyan.zhao/work/dataset/EMOSET/test.json")
    parser.add_argument("--bboxes_json", type=str, default=None)
    parser.add_argument("--EMOSET_dataset_root", type=str, default="/data/xiyan.zhao/work/dataset/EMOSET")
    

    # --- 模型配置 ---
    parser.add_argument("--model_name", type=str, default="llava_qwen")
    parser.add_argument("--conv_template", type=str, default="qwen_1_5")

    # --- 核心算法参数 ---
    parser.add_argument("--confidence_threshold", type=float, default=0.3, help="触发 TTT 的置信度 Gap 阈值")
    parser.add_argument("--ttt_steps", type=int, default=15, help="TTT 优化步数")
    parser.add_argument("--ttt_lr", type=float, default=1e-3, help="TTT 学习率")
    parser.add_argument("--num_latents", type=int, default=4, help="思考 Token 的数量")
    parser.add_argument("--init_noise", type=float, default=0.05, help="初始化噪声标准差 (Sigma)")
    parser.add_argument("--inject_scale", type=float, default=0.2, help="视觉线索注入比例")    
    parser.add_argument("--lambda_align", type=float, default=0.1, help="对齐 Loss 权重")
    parser.add_argument("--lambda_ortho", type=float, default=0.2, help="对齐 Loss 权重")
    parser.add_argument("--entropy_stop", type=float, default=0.35, help="熵值早停阈值")
    parser.add_argument("--debug", type=bool,default=False,help="是否开启 Debug 模式")

    return parser.parse_args()