import pytest
import gymnasium as gym
from src.models.agent import Agent

from src.envs.collect_data import collect_rollouts

import torch

def test_rollout_buffer_shapes():
    STATE_DIM = 8
    ACTION_DIM = 4
    N_UPDATES = 1000
    N_EPOCHS = 4
    N_AGENTS = 16
    CHECKPOINT_EVERY_N_STEPS = 1000
    RECORD_EP_EVERY_N_STEPS = 1000
    REPORT_EVERY_N_STEPS = 1
    MINIBATCH_SIZE = 256
    N_TIMESTEPS = 1024
    LEARNING_RATE = 1e-4

    envs = gym.make_vec(
        "LunarLander-v3", 
        num_envs=N_AGENTS, 
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = Agent(STATE_DIM, ACTION_DIM, device).to(device)
    states, actions_taken, action_logprobs, rewards, predicted_values, target_values, advantages = collect_rollouts(envs, agent, state_dim=STATE_DIM, n_timesteps=N_TIMESTEPS)
    
    B, T, _ = states.shape
    
    print(f"\nState Shape:\t{states.shape}\n",
          f"Actions Shape:\t{action_logprobs.shape}\n",
          f"Rewards Shape:\t{rewards.shape}\n",
          f"Predicted Values Shape:\t{predicted_values.shape}\n",
          f"Target Values Shape:\t{target_values.shape}\n",
          f"Advantages Shape:\t{advantages.shape}")
    
    for i in range(N_EPOCHS):
        indices = torch.randperm(T)
        for start in range(0, T, MINIBATCH_SIZE):
            mb_idx = indices[start:start+MINIBATCH_SIZE]
            
            mb_actions, mb_new_sampled_actions, _, mb_new_values = agent(states[:, mb_idx, :].squeeze(-1))
            mb_old_sampled_actions = actions_taken[:, mb_idx]
            mb_action_logprobs = action_logprobs[:, mb_idx]
            mb_target_values = target_values[:, mb_idx, :].squeeze(-1)
            mb_advantages =advantages[:, mb_idx, :].squeeze(-1)
            mb_new_action_logprobs = mb_actions.log_prob(mb_old_sampled_actions)
    
            print(f"\nMB Action Shape:\t{mb_action_logprobs.shape}\n",
                f"MB New Action Shape:\t{mb_new_action_logprobs.shape}\n",
                f"MB New Values Shape:\t{mb_new_values.shape}\n",
                f"MB Target Values Shape:\t{mb_target_values.shape}\n",
                f"MB Advantages Shape:\t{mb_advantages.shape}")
   
    assert states.shape == (2, N_TIMESTEPS, 8)
    
test_rollout_buffer_shapes()