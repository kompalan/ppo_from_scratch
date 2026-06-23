import gymnasium as gym
from gymnasium.vector import VectorEnv
import torch
from torch import nn
from typing import Any
import numpy as np

def collect_target_values(rewards: torch.Tensor, gamma=0.99, final_value=None) -> torch.Tensor:
    returns = torch.zeros_like(rewards)
    _, T, _ = rewards.shape
    returns[:, -1] = rewards[:, -1]
    
    for i in range(T-2, -1, -1):
        returns[:, i] = rewards[:, i] + gamma * returns[:, i+1]
    
    return returns.reshape_as(rewards)
    
def collect_advantages(rewards: torch.Tensor, predicted_values: torch.Tensor, gamma: float=0.99, lmbda: float=1.0, final_value=None) -> torch.Tensor:
    # print(predicted_values)
    _, T, _ = rewards.shape
    advantages = torch.zeros_like(rewards)
    
    if final_value is not None:
        advantages[:, -1] = rewards[:, -1] + (gamma * final_value) - predicted_values[:, -1]
    else:
        advantages[:, -1] = rewards[:, -1] - predicted_values[:, -1]
    
    next_adv = advantages[:, -1]
    
    for i in range(T-2, -1, -1):
        delta = rewards[:, i] + (gamma) * predicted_values[:, i+1] - predicted_values[:, i]
        next_adv = delta + (gamma*lmbda) * next_adv
        advantages[:, i] = next_adv
    
    return advantages.reshape_as(rewards)

def collect_rollouts(
    envs: VectorEnv[Any, Any, Any],
    agent: nn.Module,
    discount_factor: float = 0.95,
    n_timesteps: int = 200,
    state_dim: int = 8,
    early_exit: bool = False,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
):
    """
    Collect trajectories using the old policy and return a tuple of
    observations, actions and rewards. Training will then shuffle and sample
    observations (states) and advantages (calculated from rewards) to train
    a new policy, which will then be used to collect more rollouts.
    
    :param envs:
        The set of vectorized environments from which to collect rollouts.
        
    :param policy:
        The policy (any `nn.Module`) that accepts a batch of observations and 
        returns a batch of actions
    
    :param value:
        The value estimator (any `nn.Module`) that accepts a batch of observations and
        returns a batch of reward estimates V(s_t)
    
    :param discount_factor:
        Defaults to 0.95. The amount to discount future returns. When calculating
        the target value.
        
    :param n_timesteps:
        Defaults to 200. The maximum timesteps to run episodes for. 
        Episode lengths will always be less than or equal to this number.
        
    :param early_exit:
        Defaults to `False`. If `True`, stop _all_ episodes if any episode 
        terminates or truncates. 
    """
    
    observations = []
    actions_taken = []
    action_logprobs = []
    rewards = []
    predicted_values = []
    terminated = []
    
    with torch.no_grad():
        state, info = envs.reset()

        for _ in range(n_timesteps):
            state = torch.tensor(state).to(device)
            observations.append(state)
            
            _, sampled_actions, log_probs, return_estimate = agent(state)
            
            sampled_actions = sampled_actions.detach()
            log_probs = log_probs.detach()
            return_estimate = return_estimate.detach()
            
            # Takes a N,state_dim state, and returns a N,action_dim response
            predicted_values.append(return_estimate)
            actions_taken.append(sampled_actions)
            action_logprobs.append(log_probs)
            
            # step (transition) through the environment with the action
            # receiving the next observation, reward and if the episode has terminated or truncated
            new_state, reward, terminated, truncated, info = envs.step(
                sampled_actions.detach().cpu().numpy()
            )
            
            reward = torch.tensor(reward).to(device)
            if early_exit and (truncated or terminated):
                # print("Early exiting!")
                break
            elif any(truncated):
                # print("Truncating!")
                # print(info)
                # final_obs = torch.tensor([float(i) for i in info["final_obs"][-1]]).to(device)
                            
                final_obs = torch.tensor(
                    np.array([info["final_obs"][i] if truncated[i] else np.zeros(state_dim)
                            for i in range(len(truncated))]),
                    dtype=torch.float32
                ).to(device)

                _, _, _, final_return_estimate = agent(final_obs)
                truncated_mask = torch.tensor(truncated, dtype=torch.float32).to(device)
                
                
                print(reward.shape, final_return_estimate.shape, truncated_mask.shape)
                reward += discount_factor * final_return_estimate.squeeze(-1).detach() * truncated_mask
                
            state = new_state
            rewards.append(reward.unsqueeze(0).T)

        final_value = None
        with torch.no_grad():
            _, _, _, final_value = agent(torch.tensor(state).to(device))  # state here is the last observed state


        # Stack list of rewards, actions, and observations to make a
        # (batch, T, M) tensor, where T is the timesteps and M is the 
        # dimension of the data.
        rewards = torch.stack(rewards, dim=1) # shape (batch, n_timesteps, 1)
        actions_taken = torch.stack(actions_taken, dim=1) # shape (batch, n_timesteps, 1)
        action_logprobs = torch.stack(action_logprobs, dim=1) # shape (batch, n_timesteps, 1)
        observations = torch.stack(observations, dim=1) # shape (batch, n_timesteps, state_dim)
        predicted_values = torch.stack(predicted_values, dim=1) # shape (batch, n_timesteps, 1)

        advantages = collect_advantages(rewards, predicted_values, gamma=discount_factor, lmbda=0.99, final_value=final_value).detach()
        
        
        target_values = (advantages + predicted_values).detach()
    
    # Give back 5 tensors containing information about the policy acting in the current environment.
    return observations.detach(), actions_taken.detach(), action_logprobs.detach(), rewards.detach(), predicted_values.detach(), target_values.detach(), advantages.detach()
