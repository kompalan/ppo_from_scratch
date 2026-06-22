import pytest
import gymnasium as gym
from src.models.value import ValueEstimator
from src.models.policy import Policy

from src.envs.collect_data import collect_rollouts
from src.metrics.calculate_accuracy import combined_loss

def test_loss_shape():
    STATE_DIM = 8
    ACTION_DIM = 4
    N_UPDATES = 10
    N_EPOCHS = 10
    N_AGENTS = 2
    CHECKPOINT_EVERY_N_STEPS = 10

    envs = gym.make_vec(
        "LunarLander-v3", 
        num_envs=N_AGENTS, 
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
    )


    policy = Policy(STATE_DIM, ACTION_DIM)
    value = ValueEstimator(STATE_DIM)
    _, actions, _, predicted_values, target_values, advantages = collect_rollouts(envs, policy, value)
    
    clip_loss, mse_loss, entropy_loss = combined_loss(policy_new=actions, policy_old=actions, predicted_values=predicted_values, target_values=target_values, advantages=advantages)
    
    print(clip_loss)
    print(clip_loss.shape)
    assert clip_loss.shape == (1,)
    assert mse_loss.shape == (1,)
    assert entropy_loss.shape == (1,)
    
test_loss_shape()