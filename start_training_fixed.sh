#!/bin/bash
# GSM8K奖励模型训练启动脚本 - 修复版本
# 解决多进程错误问题

set -e

echo "=== GSM8K奖励模型训练启动脚本 (修复版本) ==="
echo "时间: $(date)"
echo

# 检查conda环境
if ! command -v conda &> /dev/null; then
    echo "❌ 错误: conda未安装或不在PATH中"
    exit 1
fi

# 检查verl环境
if ! conda env list | grep -q verl; then
    echo "❌ 错误: verl环境不存在"
    echo "请先创建verl环境: conda create -n verl python=3.10"
    exit 1
fi

# 激活环境
echo "🔄 激活verl环境..."
source ~/.bashrc
conda activate verl

# 检查Python环境
echo "🐍 Python环境: $(which python)"
echo "📦 Python版本: $(python --version)"

# 检查数据文件
echo "📁 检查数据文件..."
gsm8k_train_path=~/data/gsm8k/train.parquet
gsm8k_test_path=~/data/gsm8k/test.parquet

if [ ! -f "$gsm8k_train_path" ]; then
    echo "❌ 错误: 训练数据文件不存在: $gsm8k_train_path"
    echo "请先运行数据处理脚本: python run_data_processing.py"
    exit 1
fi

if [ ! -f "$gsm8k_test_path" ]; then
    echo "❌ 错误: 测试数据文件不存在: $gsm8k_test_path"
    echo "请先运行数据处理脚本: python run_data_processing.py"
    exit 1
fi

echo "✅ 数据文件检查通过"

# 检查GPU
echo "🖥️  检查GPU..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
else
    echo "⚠️  警告: nvidia-smi未找到，无法检查GPU状态"
fi

# 创建必要目录
echo "📂 创建输出目录..."
mkdir -p outputs
mkdir -p checkpoints
mkdir -p ~/ray_temp

# 设置环境变量 - 修复多进程问题
echo "🔧 设置环境变量..."
export RAY_TMPDIR=~/ray_temp
export VLLM_ATTENTION_BACKEND=XFORMERS
export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 禁用多进程处理
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

# 训练参数
model_path=Qwen/Qwen2.5-0.5B-Instruct
num_gpus=1
batch_size=4  # 进一步减小批次大小
project_name='qunying-gsm8k-rm'
experiment_name="Qwen2.5-0.5B-Instruct-gsm8k-rm-$(date +%Y%m%d_%H%M%S)"
seed=2024

echo "🚀 开始训练GSM8K奖励模型..."
echo "📊 训练参数:"
echo "   模型: $model_path"
echo "   GPU数量: $num_gpus"
echo "   批次大小: $batch_size"
echo "   实验名称: $experiment_name"
echo

# 运行训练 - 使用修复的参数
echo "⏳ 启动训练进程..."
python3 -m recipe.prime.main_prime \
    data.train_files="['$gsm8k_train_path']" \
    data.val_files="['$gsm8k_test_path']" \
    data.train_batch_size=$batch_size \
    data.max_prompt_length=512 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=false \
    data.filter_accuracy=false \
    data.accuracy_lower_bound=0.0 \
    data.accuracy_upper_bound=1.0 \
    data.oversample_factor=1 \
    data.filter_overlong_prompts_workers=1 \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.actor.ppo_mini_batch_size=$((batch_size*num_gpus)) \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    algorithm.adv_estimator=rloo \
    algorithm.use_kl_in_reward=false \
    reward_model.model.path=$model_path \
    reward_model.micro_batch_size_per_gpu=1 \
    reward_model.model.seed=$seed \
    reward_model.model.update=after \
    reward_model.model.beta_train=0.05 \
    reward_model.model.optim.lr=1e-6 \
    reward_model.model.optim.grad_clip=10.0 \
    reward_model.model.input_tokenizer=null \
    reward_model.mini_batch_size=$((batch_size*num_gpus)) \
    custom_reward_function.path=gsm8k_rm_training/gsm8k_reward_function.py \
    custom_reward_function.name=compute_score \
    trainer.val_before_train=false \
    trainer.logger='["console"]' \
    trainer.project_name="$project_name" \
    trainer.experiment_name="$experiment_name" \
    trainer.n_gpus_per_node=$num_gpus \
    trainer.nnodes=1 \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.total_epochs=2 2>&1 | tee outputs/gsm8k_rm_training_fixed_$(date +%Y%m%d_%H%M%S).log

# 检查训练结果
if [ $? -eq 0 ]; then
    echo
    echo "🎉 训练完成！"
    echo "📁 检查点保存在: checkpoints/$project_name/$experiment_name"
    echo "📄 日志文件保存在: outputs/"
    echo "⏰ 完成时间: $(date)"
else
    echo
    echo "❌ 训练失败！"
    echo "📄 请检查日志文件: outputs/"
    echo "⏰ 失败时间: $(date)"
    exit 1
fi
