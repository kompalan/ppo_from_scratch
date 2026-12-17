import pytest
import gymnasium as gym
from src.models.agent import Agent

from src.envs.collect_data import collect_rollouts
from src.metrics.calculate_accuracy import combined_loss

import torch

def test_loss_shape():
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
    
    clip_loss, mse_loss, entropy_loss = combined_loss(policy_new=action_logprobs, policy_old=action_logprobs, predicted_values=predicted_values, target_values=target_values, advantages=advantages)
    
    print(clip_loss)
    print(clip_loss.shape)
    assert clip_loss.shape == (1,)
    assert mse_loss.shape == (1,)
    assert entropy_loss.shape == (1,)
    
test_loss_shape()