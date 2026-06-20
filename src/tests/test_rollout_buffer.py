import pytest
import gymnasium as gym
from src.models.value import ValueEstimator
from src.models.policy import Policy

from src.envs.collect_data import collect_rollouts


def test_rollout_buffer_shapes():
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
    states, actions, rewards, predicted_values, target_values, advantages = collect_rollouts(envs, policy, value)
    
    
    print(f"\nState Shape:\t{states.shape}\n",
          f"Actions Shape:\t{actions.shape}\n",
          f"Rewards Shape:\t{rewards.shape}\n",
          f"Predicted Values Shape:\t{predicted_values.shape}\n",
          f"Target Values Shape:\t{target_values.shape}\n",
          f"Advantages Shape:\t{advantages.shape}")
    
    assert states.shape == (2, 200, 8)
    
test_rollout_buffer_shapes()