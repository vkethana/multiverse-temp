# Reference Running: bash train/sft.sh
# {'train_runtime': 5268.8407, 'train_samples_per_second': 0.949, 'train_steps_per_second': 0.119, 'train_loss': 0.1172730620391667, 'epoch': 5.0}
uid="$(date +%Y_%m_%d_%H_%M_%S)"
base_model="Qwen/Qwen3-8B"

#base_model="Qwen/Qwen2.5-32B-Instruct"
#base_model="Qwen/Qwen2.5-7B-Instruct"
#base_model="Qwen/Qwen2.5-1.5B-Instruct"
#base_model="Qwen/Qwen2.5-0.5B-Instruct"
lr=1e-5
min_lr=0
epochs=1
weight_decay=1e-4 # -> the same training pipe as slurm_training
micro_batch_size=4 # -> batch_size will be 16 if 16 gpus
gradient_accumulation_steps=1 # requires more GPU memory
max_steps=-1
#gpu_count=$(nvidia-smi -L | wc -l)
push_to_hub=false

# MAKE SURE THESE TWO MATCH!!!
#export CUDA_VISIBLE_DEVICES=0,3,4,5,6,7
export CUDA_VISIBLE_DEVICES=4,5,6,7
gpu_count=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_DISABLE=1

torchrun --nproc-per-node ${gpu_count} --master_port 12345 \
    train/sft_multiverse.py \
    --block_size=16384 \
    --per_device_train_batch_size=${micro_batch_size} \
    --per_device_eval_batch_size=${micro_batch_size} \
    --gradient_accumulation_steps=${gradient_accumulation_steps} \
    --num_train_epochs=${epochs} \
    --train_file_path="Multiverse4FM/Multiverse-1K-mixed" \
    --model_name=${base_model} \
    --warmup_ratio=0.05 \
    --deepspeed="train/ds_config_zero3.json" \
    --bf16=True \
    --eval_strategy="no" \
    --logging_steps=1 \
    --lr_scheduler_type="cosine" \
    --learning_rate=${lr} \
    --weight_decay=${weight_decay} \
    --adam_beta1=0.9 \
    --adam_beta2=0.95 \
    --output_dir="ckpts/Multiverse-${uid}" \
    --push_to_hub=${push_to_hub} \
    --save_only_model=True \
    --gradient_checkpointing=True \
    --use-liger=False \
    --accelerator_config='{"gradient_accumulation_kwargs": {"sync_each_batch": true}}' 

