#!/usr/bin/env python3
"""
GSM8K数据处理脚本
运行此脚本来处理GSM8K数据集并保存为verl框架所需的格式
"""

import pandas as pd
import json
import os
from pathlib import Path
from datasets import load_dataset
import re
from tqdm import tqdm


def extract_answer_from_solution(solution: str) -> str:
    """从GSM8K解决方案中提取最终答案"""
    if not solution:
        return ""
    
    # 寻找 #### 后面的内容
    pattern = r'####\s*([+-]?\d+(?:\.\d+)?)'
    match = re.search(pattern, solution)
    if match:
        return match.group(1).strip()
    
    # 如果没有找到 #### 格式，尝试寻找最后一个数字
    numbers = re.findall(r'[+-]?\d+(?:\.\d+)?', solution)
    if numbers:
        return numbers[-1]
    
    return ""


def convert_gsm8k_to_verl_format(example, split_name="train"):
    """将GSM8K数据转换为verl框架所需的格式"""
    # 构建提示
    prompt_content = example['question'] + " Let's think step by step and output the final answer after \"####\"."
    
    # 提取答案
    ground_truth = extract_answer_from_solution(example['answer'])
    
    # 构建verl格式的数据
    verl_data = {
        "data_source": "openai/gsm8k",
        "prompt": [{
            "role": "user",
            "content": prompt_content
        }],
        "ability": "math",
        "reward_model": {
            "style": "rule",
            "ground_truth": ground_truth
        },
        "extra_info": {
            "answer": example['answer'],
            "question": example['question'],
            "split": split_name
        }
    }
    
    return verl_data


def main():
    print("=== GSM8K数据处理脚本 ===")
    
    # 加载GSM8K数据集
    print("加载GSM8K数据集...")
    gsm8k_dataset = load_dataset("gsm8k", "main")
    
    print(f"训练集大小: {len(gsm8k_dataset['train'])}")
    print(f"测试集大小: {len(gsm8k_dataset['test'])}")
    
    # 创建输出目录
    output_dir = Path.home() / "data" / "gsm8k"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {output_dir}")
    
    # 处理训练数据
    print("\n处理训练数据...")
    train_data = []
    
    for i, example in enumerate(tqdm(gsm8k_dataset['train'], desc="处理训练数据")):
        try:
            converted = convert_gsm8k_to_verl_format(example, "train")
            if converted['reward_model']['ground_truth']:
                train_data.append(converted)
        except Exception as e:
            print(f"处理第{i}个训练样本时出错: {e}")
            continue
    
    print(f"成功处理 {len(train_data)} 个训练样本")
    print(f"处理成功率: {len(train_data)/len(gsm8k_dataset['train'])*100:.2f}%")
    
    # 处理测试数据
    print("\n处理测试数据...")
    test_data = []
    
    for i, example in enumerate(tqdm(gsm8k_dataset['test'], desc="处理测试数据")):
        try:
            converted = convert_gsm8k_to_verl_format(example, "test")
            if converted['reward_model']['ground_truth']:
                test_data.append(converted)
        except Exception as e:
            print(f"处理第{i}个测试样本时出错: {e}")
            continue
    
    print(f"成功处理 {len(test_data)} 个测试样本")
    print(f"处理成功率: {len(test_data)/len(gsm8k_dataset['test'])*100:.2f}%")
    
    # 保存数据
    print("\n保存数据...")
    
    # 保存训练数据
    train_output_path = output_dir / "train.parquet"
    train_df = pd.DataFrame(train_data)
    train_df.to_parquet(train_output_path, index=False)
    print(f"训练数据已保存到: {train_output_path}")
    print(f"文件大小: {train_output_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    # 保存测试数据
    test_output_path = output_dir / "test.parquet"
    test_df = pd.DataFrame(test_data)
    test_df.to_parquet(test_output_path, index=False)
    print(f"测试数据已保存到: {test_output_path}")
    print(f"文件大小: {test_output_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    # 验证数据
    print("\n验证保存的数据...")
    loaded_train = pd.read_parquet(train_output_path)
    loaded_test = pd.read_parquet(test_output_path)
    
    print(f"重新加载的训练数据形状: {loaded_train.shape}")
    print(f"重新加载的测试数据形状: {loaded_test.shape}")
    
    # 显示样本
    print("\n=== 数据样本 ===")
    sample = loaded_train.iloc[0]
    print(f"数据源: {sample['data_source']}")
    print(f"提示: {sample['prompt'][0]['content'][:100]}...")
    print(f"能力: {sample['ability']}")
    print(f"奖励模型: {sample['reward_model']}")
    
    print("\n=== 处理完成 ===")
    print("数据已成功处理并保存到:")
    print(f"  训练数据: {train_output_path}")
    print(f"  测试数据: {test_output_path}")
    print("\n现在可以使用这些数据进行verl框架训练！")


if __name__ == "__main__":
    main()
