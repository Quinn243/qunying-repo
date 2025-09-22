"""
GSM8K奖励模型验证脚本
用于验证训练好的奖励模型在测试集上的性能
"""
import pandas as pd
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any
import numpy as np


def load_test_data(test_path: str) -> pd.DataFrame:
    """加载测试数据"""
    return pd.read_parquet(test_path)


def extract_answer_from_response(response: str) -> str:
    """从模型回答中提取最终答案"""
    if not response:
        return ""
    
    import re
    # 寻找 #### 后面的内容
    pattern = r'####\s*([+-]?\d+(?:\.\d+)?)'
    match = re.search(pattern, response)
    if match:
        return match.group(1).strip()
    
    # 如果没有找到 #### 格式，尝试寻找最后一个数字
    numbers = re.findall(r'[+-]?\d+(?:\.\d+)?', response)
    if numbers:
        return numbers[-1]
    
    return ""


def compute_accuracy(predictions: List[str], ground_truths: List[str]) -> float:
    """计算准确率"""
    correct = 0
    total = len(predictions)
    
    for pred, gt in zip(predictions, ground_truths):
        pred_clean = str(pred).strip()
        gt_clean = str(gt).strip()
        
        if pred_clean == gt_clean:
            correct += 1
        else:
            # 尝试数值比较
            try:
                pred_num = float(pred_clean)
                gt_num = float(gt_clean)
                if abs(pred_num - gt_num) < 1e-6:
                    correct += 1
            except ValueError:
                pass
    
    return correct / total if total > 0 else 0.0


def analyze_results(test_df: pd.DataFrame, results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析结果"""
    # 提取预测答案和真实答案
    predictions = []
    ground_truths = []
    
    for i, result in enumerate(results):
        response = result.get('response', '')
        pred_answer = extract_answer_from_response(response)
        predictions.append(pred_answer)
        
        # 从原始数据中获取真实答案
        reward_model_info = test_df.iloc[i]['reward_model']
        if isinstance(reward_model_info, str):
            reward_model_info = json.loads(reward_model_info)
        ground_truth = reward_model_info.get('ground_truth', '')
        ground_truths.append(ground_truth)
    
    # 计算准确率
    accuracy = compute_accuracy(predictions, ground_truths)
    
    # 统计信息
    total_samples = len(results)
    valid_predictions = sum(1 for p in predictions if p != "")
    empty_predictions = total_samples - valid_predictions
    
    return {
        'total_samples': total_samples,
        'valid_predictions': valid_predictions,
        'empty_predictions': empty_predictions,
        'accuracy': accuracy,
        'predictions': predictions,
        'ground_truths': ground_truths
    }


def main():
    parser = argparse.ArgumentParser(description='验证GSM8K奖励模型')
    parser.add_argument('--test_data', type=str, default='~/data/gsm8k/test.parquet',
                       help='测试数据路径')
    parser.add_argument('--results_file', type=str, required=True,
                       help='模型预测结果文件路径')
    parser.add_argument('--output_file', type=str, default='validation_results.json',
                       help='验证结果输出文件')
    
    args = parser.parse_args()
    
    # 加载测试数据
    print(f"加载测试数据: {args.test_data}")
    test_df = load_test_data(args.test_data)
    print(f"测试样本数量: {len(test_df)}")
    
    # 加载预测结果
    print(f"加载预测结果: {args.results_file}")
    with open(args.results_file, 'r') as f:
        results = json.load(f)
    print(f"预测结果数量: {len(results)}")
    
    # 分析结果
    print("分析结果...")
    analysis = analyze_results(test_df, results)
    
    # 打印结果
    print("\n=== 验证结果 ===")
    print(f"总样本数: {analysis['total_samples']}")
    print(f"有效预测数: {analysis['valid_predictions']}")
    print(f"空预测数: {analysis['empty_predictions']}")
    print(f"准确率: {analysis['accuracy']:.4f} ({analysis['accuracy']*100:.2f}%)")
    
    # 保存结果
    output_data = {
        'accuracy': analysis['accuracy'],
        'total_samples': analysis['total_samples'],
        'valid_predictions': analysis['valid_predictions'],
        'empty_predictions': analysis['empty_predictions'],
        'detailed_results': [
            {
                'prediction': pred,
                'ground_truth': gt,
                'correct': pred == gt
            }
            for pred, gt in zip(analysis['predictions'], analysis['ground_truths'])
        ]
    }
    
    with open(args.output_file, 'w') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n详细结果已保存到: {args.output_file}")


if __name__ == "__main__":
    main()
