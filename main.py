import gymnasium as gym
import torch
from models.value import ValueEstimator
from models.policy import Policy

from envs.collect_data import collect_rollouts

envs = gym.make_vec("LunarLander-v3", num_envs=2, vectorization_mode="async")
state_dim = 8
action_dim = 4

policy = Policy(state_dim, action_dim)
value = ValueEstimator(state_dim)


states, actions, rewards, predicted_values, target_values = collect_rollouts(envs, policy, value)

print(f"States:\n{states.shape}\n")
print(f"Actions:\n{actions.shape}\n")
print(f"Rewards:\n{rewards.shape}\n")
print(f"Predicted Values:\n{predicted_values.shape}\n")
print(f"Target Values:\n{target_values.shape}\n")
