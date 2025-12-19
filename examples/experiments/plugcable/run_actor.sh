export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
export XLA_PYTHON_CLIENT_MEM_FRACTION=.1 && \
export WANDB_ENTITY=zjq19990202@gmail.com
export WANDB_API_KEY=0a88034024ec899c79a9809b84c3a4f01c8b191d 
export HF_ENDPOINT=https://hf-mirror.com
python ../../train_rlpd.py "$@" \
    --config_path lerobot_config.yaml
    #-eval_checkpoint_step=40000 \
    #-eval_n_trajs=100\
    #-W error::UserWarning 

    

