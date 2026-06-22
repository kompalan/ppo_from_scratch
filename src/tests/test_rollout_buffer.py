import pytest
import gymnasium as gym
from src.models.value import ValueEstimator
from src.models.policy import Policy

from src.envs.collect_data import collect_rollouts

import torch

def test_rollout_buffer_shapes():
    STATE_DIM = 8
    ACTION_DIM = 4
    N_UPDATES = 10
    N_EPOCHS = 10
    N_AGENTS = 2 
    CHECKPOINT_EVERY_N_STEPS = 200
    REPORT_EVERY_N_STEPS = 10
    MINIBATCH_SIZE = 64
    N_TIMESTEPS = MINIBATCH_SIZE * 10

    envs = gym.make_vec(
        "LunarLander-v3", 
        num_envs=N_AGENTS, 
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
    )


    policy = Policy(STATE_DIM, ACTION_DIM)
    value = ValueEstimator(STATE_DIM)

    states, action_logprobs, rewards, predicted_values, target_values, advantages = collect_rollouts(envs, policy, value, n_timesteps=N_TIMESTEPS)
    B, T, _ = states.shape
    
    print(f"\nState Shape:\t{states.shape}\n",
          f"Actions Shape:\t{action_logprobs.shape}\n",
          f"Rewards Shape:\t{rewards.shape}\n",
          f"Predicted Values Shape:\t{predicted_values.shape}\n",
          f"Target Values Shape:\t{target_values.shape}\n",
          f"Advantages Shape:\t{advantages.shape}")
    
    for i in range(N_EPOCHS):
        new_policy = policy(states)
        new_action_logprobs = torch.amax(torch.log(new_policy), dim=-1, keepdim=True)
        new_values = value(states)
        
        print(f"New Policy Shape:\t{new_policy.shape}")
        print(f"New Actions Shape:\t{new_action_logprobs.shape}")
        
        indices = torch.randperm(T)
        for start in range(0, T, MINIBATCH_SIZE):
            mb_idx = indices[start:start+MINIBATCH_SIZE]
            mb_action_logprobs = action_logprobs[:, mb_idx, :]
            mb_new_action_logprobs = new_action_logprobs[:, mb_idx, :]
            mb_new_values = new_values[:, mb_idx, :]
            mb_target_values = target_values[:, mb_idx, :]
            mb_advantages =advantages[:, mb_idx, :]
    
            print(f"\nMB Action Shape:\t{mb_action_logprobs.shape}\n",
                f"MB New Action Shape:\t{mb_new_action_logprobs.shape}\n",
                f"MB New Values Shape:\t{mb_new_values.shape}\n",
                f"MB Target Values Shape:\t{mb_target_values.shape}\n",
                f"MB Advantages Shape:\t{mb_advantages.shape}")
   
    assert states.shape == (2, N_TIMESTEPS, 8)
    
test_rollout_buffer_shapes()