# GSM8K奖励模型训练项目

本项目使用verl框架在GSM8K数据集上训练Qwen2.5-Instruct奖励模型。

## 项目结构

```
qunying/
├── gsm8k_rm_training/
│   └── gsm8k_reward_function.py    # GSM8K奖励函数实现
├── configs/
│   └── gsm8k_rm_config.yaml        # 训练配置文件
├── scripts/
│   ├── train_gsm8k_rm.sh           # 完整训练脚本
│   ├── run_gsm8k_rm_training.sh    # 简化训练脚本
│   └── validate_gsm8k_rm.py        # 验证脚本
├── outputs/                         # 训练日志输出目录
├── checkpoints/                     # 模型检查点目录
└── README.md                        # 项目说明文档
```

## 环境要求

- Python 3.10+
- PyTorch 2.6.0+
- CUDA 12.4+
- verl框架
- vllm
- 其他依赖包（见requirements.txt）

## 数据准备

确保GSM8K数据集位于以下路径：
- 训练数据: `~/data/gsm8k/train.parquet`
- 测试数据: `~/data/gsm8k/test.parquet`

数据集应包含以下字段：
- `prompt`: 数学问题提示
- `reward_model`: 包含ground_truth的奖励信息
- `extra_info`: 额外信息

## 快速开始

### 1. 激活环境

```bash
conda activate verl
```

### 2. 运行训练

使用简化脚本（推荐）：
```bash
cd /home/ubuntu/workspace/qunying
chmod +x scripts/run_gsm8k_rm_training.sh
./scripts/run_gsm8k_rm_training.sh
```

或使用完整脚本：
```bash
chmod +x scripts/train_gsm8k_rm.sh
./scripts/train_gsm8k_rm.sh
```

### 3. 监控训练

训练日志会实时输出到控制台，同时保存到`outputs/`目录。

### 4. 验证模型

训练完成后，使用验证脚本评估模型性能：
```bash
python scripts/validate_gsm8k_rm.py \
    --test_data ~/data/gsm8k/test.parquet \
    --results_file path/to/prediction_results.json \
    --output_file validation_results.json
```

## 配置说明

### 主要训练参数

- **模型**: Qwen/Qwen2.5-0.5B-Instruct
- **批次大小**: 8（可根据GPU内存调整）
- **学习率**: 5e-7 (actor), 1e-6 (reward model)
- **训练轮次**: 3
- **最大提示长度**: 512
- **最大回答长度**: 256

### 内存优化设置

- `param_offload: true` - 参数卸载到CPU
- `optimizer_offload: true` - 优化器卸载到CPU
- `enable_gradient_checkpointing: true` - 梯度检查点
- `gpu_memory_utilization: 0.6` - GPU内存利用率

## 奖励函数

项目使用自定义的GSM8K奖励函数，基于以下规则：
1. 从模型回答中提取最终答案（#### 格式）
2. 与标准答案进行精确匹配
3. 正确回答得1分，错误回答得0分

## 输出文件

- **检查点**: `checkpoints/qunying-gsm8k-rm/实验名称/`
- **日志**: `outputs/gsm8k_rm_training_时间戳.log`
- **验证结果**: `validation_results.json`

## 故障排除

### 常见问题

1. **内存不足**: 减小`batch_size`和`micro_batch_size_per_gpu`
2. **Flash-attn错误**: 设置`VLLM_ATTENTION_BACKEND=XFORMERS`
3. **CUDA错误**: 检查CUDA版本兼容性

### 环境变量

```bash
export RAY_TMPDIR=~/ray_temp
export VLLM_ATTENTION_BACKEND=XFORMERS
export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## 参考

- [verl官方文档](https://verl.readthedocs.io/)
- [GSM8K数据集](https://github.com/openai/grade-school-math)
- [Qwen2.5模型](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
