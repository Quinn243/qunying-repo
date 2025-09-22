"""
GSM8K数学问题奖励函数
用于训练奖励模型，基于模型回答与标准答案的匹配程度给出奖励
"""
import re
import json
from typing import Dict, Any, List


def extract_answer_from_response(response: str) -> str:
    """
    从模型回答中提取最终答案
    寻找 #### 后面的数字
    """
    if not response:
        return ""
    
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


def compute_gsm8k_reward(response: str, ground_truth: str) -> float:
    """
    计算GSM8K问题的奖励分数
    
    Args:
        response: 模型的回答
        ground_truth: 标准答案
    
    Returns:
        奖励分数 (0.0 或 1.0)
    """
    if not response or not ground_truth:
        return 0.0
    
    # 提取模型回答中的答案
    predicted_answer = extract_answer_from_response(response)
    
    if not predicted_answer:
        return 0.0
    
    # 比较答案（转换为字符串进行比较）
    predicted_answer = str(predicted_answer).strip()
    ground_truth = str(ground_truth).strip()
    
    # 精确匹配
    if predicted_answer == ground_truth:
        return 1.0
    
    # 尝试数值比较（处理可能的格式差异）
    try:
        pred_num = float(predicted_answer)
        gt_num = float(ground_truth)
        if abs(pred_num - gt_num) < 1e-6:
            return 1.0
    except ValueError:
        pass
    
    return 0.0


def compute_score(samples: List[Dict[str, Any]]) -> List[float]:
    """
    批量计算奖励分数
    
    Args:
        samples: 包含response和reward_model信息的样本列表
    
    Returns:
        奖励分数列表
    """
    rewards = []
    
    for sample in samples:
        response = sample.get('response', '')
        reward_model_info = sample.get('reward_model', {})
        
        if isinstance(reward_model_info, str):
            try:
                reward_model_info = json.loads(reward_model_info)
            except json.JSONDecodeError:
                reward_model_info = {}
        
        ground_truth = reward_model_info.get('ground_truth', '')
        
        reward = compute_gsm8k_reward(response, ground_truth)
        rewards.append(reward)
    
    return rewards


# 测试函数
if __name__ == "__main__":
    # 测试样例
    test_cases = [
        {
            "response": "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether in April and May.\n#### 72",
            "reward_model": {"ground_truth": "72", "style": "rule"}
        },
        {
            "response": "Weng earns 12/60 = $0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = $10.\n#### 10",
            "reward_model": {"ground_truth": "10", "style": "rule"}
        },
        {
            "response": "The answer is 25.",
            "reward_model": {"ground_truth": "25", "style": "rule"}
        },
        {
            "response": "I think the answer is 30.",
            "reward_model": {"ground_truth": "25", "style": "rule"}
        }
    ]
    
    print("测试GSM8K奖励函数:")
    for i, case in enumerate(test_cases):
        reward = compute_score([case])[0]
        print(f"测试 {i+1}: 奖励 = {reward}")
        print(f"  回答: {case['response'][:50]}...")
        print(f"  标准答案: {case['reward_model']['ground_truth']}")
        print()
