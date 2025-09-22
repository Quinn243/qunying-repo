#!/bin/bash
# GSM8K奖励模型训练脚本
# 使用Qwen2.5-Instruct模型在GSM8K数据集上训练奖励模型

set -x -e

# 环境设置
source ~/.bashrc
conda activate verl
echo "PYTHON ENV: $(which python)"

# 环境变量设置
export RAY_TMPDIR=~/ray_temp
export RAY_DEDUP_LOGS=0
export VLLM_ATTENTION_BACKEND=XFORMERS
export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 数据路径
gsm8k_train_path=~/data/gsm8k/train.parquet
gsm8k_test_path=~/data/gsm8k/test.parquet

# 训练参数
model_path=Qwen/Qwen2.5-0.5B-Instruct
declare -i num_gpus=1
declare -i batch_size=16
project_name='qunying-gsm8k-rm'
experiment_name="Qwen2.5-0.5B-Instruct-gsm8k-rm-$(date +%Y%m%d_%H%M%S)"
seed=2024

# 数据文件列表
train_files="['$gsm8k_train_path']"
test_files="['$gsm8k_test_path']"

echo "开始训练GSM8K奖励模型..."
echo "模型: $model_path"
echo "训练数据: $gsm8k_train_path"
echo "测试数据: $gsm8k_test_path"
echo "实验名称: $experiment_name"

# 运行训练
python3 -m recipe.prime.main_prime \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=$batch_size \
    data.max_prompt_length=512 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.filter_accuracy=False \
    data.accuracy_lower_bound=0.0 \
    data.accuracy_upper_bound=1.0 \
    data.oversample_factor=1 \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$((batch_size*num_gpus)) \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    algorithm.adv_estimator=rloo \
    algorithm.use_kl_in_reward=False \
    reward_model.model.path=$model_path \
    reward_model.micro_batch_size_per_gpu=2 \
    reward_model.model.seed=$seed \
    reward_model.model.update=after \
    reward_model.model.beta_train=0.05 \
    reward_model.model.optim.lr=1e-6 \
    reward_model.model.optim.grad_clip=10.0 \
    reward_model.model.input_tokenizer=null \
    reward_model.mini_batch_size=$((batch_size*num_gpus)) \
    custom_reward_function.path=gsm8k_rm_training/gsm8k_reward_function.py \
    custom_reward_function.name=compute_score \
    trainer.val_before_train=False \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="$project_name" \
    trainer.experiment_name="$experiment_name" \
    trainer.n_gpus_per_node=$num_gpus \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.total_epochs=5 2>&1 | tee outputs/gsm8k_rm_training_$(date +%Y%m%d_%H%M%S).log

echo "训练完成！"
echo "检查点保存在: checkpoints/$project_name/$experiment_name"
