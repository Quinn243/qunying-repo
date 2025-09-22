#!/bin/bash
# 简化的GSM8K奖励模型训练脚本
# 避免多进程问题，使用最小配置

set -e

echo "=== 简化版GSM8K奖励模型训练 ==="
echo "时间: $(date)"

# 激活环境
source ~/.bashrc
conda activate verl

# 设置环境变量
export RAY_TMPDIR=~/ray_temp
export VLLM_ATTENTION_BACKEND=XFORMERS
export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

# 创建输出目录
mkdir -p outputs
mkdir -p checkpoints

# 训练参数 - 最小配置
model_path=Qwen/Qwen2.5-0.5B-Instruct
batch_size=2  # 最小批次大小
project_name='qunying-gsm8k-rm-simple'
experiment_name="simple-gsm8k-rm-$(date +%Y%m%d_%H%M%S)"

echo "开始训练..."
echo "模型: $model_path"
echo "批次大小: $batch_size"
echo "实验名称: $experiment_name"

# 运行训练 - 最小配置
python3 -m recipe.prime.main_prime \
    data.train_files="['/home/ubuntu/data/gsm8k/train.parquet']" \
    data.val_files="['/home/ubuntu/data/gsm8k/test.parquet']" \
    data.train_batch_size=$batch_size \
    data.max_prompt_length=256 \
    data.max_response_length=128 \
    data.filter_overlong_prompts=false \
    data.filter_accuracy=false \
    data.oversample_factor=1 \
    data.filter_overlong_prompts_workers=1 \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.actor.ppo_mini_batch_size=$batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    algorithm.adv_estimator=rloo \
    algorithm.use_kl_in_reward=false \
    reward_model.model.path=$model_path \
    reward_model.micro_batch_size_per_gpu=1 \
    reward_model.model.seed=2024 \
    reward_model.model.update=after \
    reward_model.model.beta_train=0.05 \
    reward_model.model.optim.lr=1e-6 \
    reward_model.model.optim.grad_clip=10.0 \
    reward_model.model.input_tokenizer=null \
    reward_model.mini_batch_size=$batch_size \
    custom_reward_function.path=gsm8k_rm_training/gsm8k_reward_function.py \
    custom_reward_function.name=compute_score \
    trainer.val_before_train=false \
    trainer.logger='["console"]' \
    trainer.project_name="$project_name" \
    trainer.experiment_name="$experiment_name" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=2 \
    trainer.test_freq=2 \
    trainer.total_epochs=1 2>&1 | tee outputs/simple_training_$(date +%Y%m%d_%H%M%S).log

echo "训练完成！"
