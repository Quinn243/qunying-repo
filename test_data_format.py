#!/usr/bin/env python3
"""
测试GSM8K数据格式
验证数据是否符合verl框架要求
"""

import pandas as pd
import json
from pathlib import Path

def test_data_format():
    """测试数据格式"""
    print("=== 测试GSM8K数据格式 ===")
    
    # 检查数据文件
    train_path = Path.home() / "data" / "gsm8k" / "train.parquet"
    test_path = Path.home() / "data" / "gsm8k" / "test.parquet"
    
    if not train_path.exists():
        print(f"❌ 训练数据文件不存在: {train_path}")
        return False
    
    if not test_path.exists():
        print(f"❌ 测试数据文件不存在: {test_path}")
        return False
    
    print(f"✅ 数据文件存在")
    
    # 加载数据
    try:
        train_df = pd.read_parquet(train_path)
        test_df = pd.read_parquet(test_path)
        print(f"✅ 数据加载成功")
        print(f"   训练数据形状: {train_df.shape}")
        print(f"   测试数据形状: {test_df.shape}")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return False
    
    # 检查必需的列
    required_columns = ['data_source', 'prompt', 'ability', 'reward_model', 'extra_info']
    missing_columns = [col for col in required_columns if col not in train_df.columns]
    
    if missing_columns:
        print(f"❌ 缺少必需的列: {missing_columns}")
        return False
    
    print(f"✅ 包含所有必需的列: {required_columns}")
    
    # 检查数据样本
    sample = train_df.iloc[0]
    print(f"\n=== 数据样本检查 ===")
    
    # 检查data_source
    if sample['data_source'] != 'openai/gsm8k':
        print(f"⚠️  警告: data_source不是预期的值: {sample['data_source']}")
    else:
        print(f"✅ data_source: {sample['data_source']}")
    
    # 检查prompt格式
    if isinstance(sample['prompt'], list) and len(sample['prompt']) > 0:
        if 'role' in sample['prompt'][0] and 'content' in sample['prompt'][0]:
            print(f"✅ prompt格式正确")
        else:
            print(f"❌ prompt格式错误: {sample['prompt']}")
            return False
    else:
        print(f"❌ prompt不是列表格式: {sample['prompt']}")
        return False
    
    # 检查ability
    if sample['ability'] == 'math':
        print(f"✅ ability: {sample['ability']}")
    else:
        print(f"⚠️  警告: ability不是预期的值: {sample['ability']}")
    
    # 检查reward_model
    if isinstance(sample['reward_model'], dict):
        if 'ground_truth' in sample['reward_model'] and 'style' in sample['reward_model']:
            print(f"✅ reward_model格式正确: {sample['reward_model']}")
        else:
            print(f"❌ reward_model缺少必需字段: {sample['reward_model']}")
            return False
    else:
        print(f"❌ reward_model不是字典格式: {sample['reward_model']}")
        return False
    
    # 检查extra_info
    if isinstance(sample['extra_info'], dict):
        required_extra = ['answer', 'question', 'split']
        missing_extra = [key for key in required_extra if key not in sample['extra_info']]
        if missing_extra:
            print(f"❌ extra_info缺少字段: {missing_extra}")
            return False
        else:
            print(f"✅ extra_info格式正确")
    else:
        print(f"❌ extra_info不是字典格式: {sample['extra_info']}")
        return False
    
    # 检查答案提取
    print(f"\n=== 答案提取测试 ===")
    ground_truth = sample['reward_model']['ground_truth']
    if ground_truth:
        print(f"✅ 成功提取答案: {ground_truth}")
    else:
        print(f"❌ 无法提取答案")
        return False
    
    # 检查提示内容
    prompt_content = sample['prompt'][0]['content']
    if "Let's think step by step" in prompt_content and "####" in prompt_content:
        print(f"✅ 提示格式正确")
    else:
        print(f"⚠️  警告: 提示格式可能不正确")
    
    print(f"\n=== 数据格式验证完成 ===")
    print(f"✅ 数据格式符合verl框架要求")
    return True

if __name__ == "__main__":
    success = test_data_format()
    if success:
        print("\n🎉 数据格式验证通过！可以开始训练。")
    else:
        print("\n❌ 数据格式验证失败！请检查数据格式。")
