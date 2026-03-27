import pandas as pd

def setup_data(csv_path):
    """读取并预处理 CSV 数据"""
    print(f"正在读取数据: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    test_data = df[df['split'] == 'test'].reset_index(drop=True)
    print(f"测试集大小: {len(test_data)}")
    return test_data