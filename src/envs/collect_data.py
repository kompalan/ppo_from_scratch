import gymnasium as gym
from gymnasium.vector import VectorEnv
import torch
from torch import nn
from typing import Any
import numpy as np

import wandb

# def collect_target_values(
#         rewards: torch.Tensor, 
#         final_value: torch.Tensor,
#         gamma=0.99) -> torch.Tensor:
#     returns = torch.zeros_like(rewards)
#     _, T, _ = rewards.shape
#     returns[:, -1] = rewards[:, -1]
    
#     for i in range(T-2, -1, -1):
#         returns[:, i] = rewards[:, i] + gamma * returns[:, i+1]
    
#     return returns.reshape_as(rewards)
    
def collect_advantages(
        rewards: torch.Tensor, 
        predicted_values: torch.Tensor, 
        dones: torch.Tensor, 
        final_value: torch.Tensor, 
        gamma: float=0.99, 
        lmbda: float=1.0
) -> torch.Tensor:
    _, T, _ = rewards.shape
    advantages = torch.zeros_like(rewards)
    
    next_adv = advantages[:, -1]

    for i in reversed(range(T)):
        next_v: torch.Tensor
        if i == T-1:
            next_v = final_value
        else:
            next_v = predicted_values[:, i+1]

        not_done = (1 - dones[:, i])
        delta = rewards[:, i] + gamma * next_v * not_done - predicted_values[:, i]
        next_adv = delta + gamma * lmbda * not_done * next_adv
        advantages[:, i] = next_adv
    
    return advantages.reshape_as(rewards)

def collect_rollouts(
    envs: VectorEnv[Any, Any, Any],
    agent: nn.Module,
    discount_factor: float = 0.95,
    n_timesteps: int = 200,
    state_dim: int = 8,
    early_exit: bool = False,
    step=0,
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
    dones = []
    episode_returns = []

    agent.eval()
    with torch.no_grad():
        state, info = envs.reset()

        for _ in range(n_timesteps):
            state = torch.tensor(state, dtype=torch.float32).to(device)
            observations.append(state)
            
            _, sampled_actions, log_probs, return_estimate, _ = agent(state)
            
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
            
            reward = torch.tensor(reward, dtype=torch.float32).to(device)[:, torch.newaxis]
            if early_exit and (any(truncated) or any(terminated)):
                break
            elif any(truncated):
                final_obs = torch.tensor(
                    np.array([
                        info["final_obs"][i] if truncated[i] 
                        else np.zeros(state_dim)
                        for i in range(len(truncated))
                    ]),
                    dtype=torch.float32
                ).to(device)

                _, _, _, final_return_estimate, _ = agent(final_obs)
                truncated_mask = torch.tensor(truncated, dtype=torch.float32).to(device)[:, np.newaxis]
                reward += discount_factor * final_return_estimate.detach() * truncated_mask
            elif any(terminated):
                # print(terminated)
                pass

            if "episode" in info:
                finished = info["_episode"]                      # bool mask of envs that just ended
                episode_returns.extend(info["episode"]["r"][finished].tolist())

            
            dones.append(torch.tensor(terminated | truncated, dtype=torch.float32, device=device)[:, torch.newaxis])
            state = new_state
            rewards.append(reward)

        final_value = None
        # with torch.no_grad():
        _, _, _, final_value, _ = agent(torch.tensor(state, dtype=torch.float32).to(device))  # state here is the last observed state


        # Stack list of rewards, actions, and observations to make a
        # (batch, T, M) tensor, where T is the timesteps and M is the 
        # dimension of the data.
        rewards = torch.stack(rewards, dim=1) # shape (batch, n_timesteps, 1)
        actions_taken = torch.stack(actions_taken, dim=1) # shape (batch, n_timesteps, 1)
        action_logprobs = torch.stack(action_logprobs, dim=1) # shape (batch, n_timesteps, 1)
        observations = torch.stack(observations, dim=1) # shape (batch, n_timesteps, state_dim)
        predicted_values = torch.stack(predicted_values, dim=1) # shape (batch, n_timesteps, 1)
        dones = torch.stack(dones, dim=1) # shape (batch, n_timesteps, 1)

        if episode_returns:
            wandb.log({"reward/episodic_return": np.mean(episode_returns)}, step=step)

        advantages = collect_advantages(
            rewards, 
            predicted_values, 
            dones, 
            final_value, 
            gamma=discount_factor, 
            lmbda=0.99
        ).detach()
        
        target_values = (advantages + predicted_values).detach()

    agent.train()
    
    # Give back 5 tensors containing information about the policy acting in the current environment.
    return (
        observations.detach(), 
        actions_taken.detach(), 
        action_logprobs.detach(), 
        rewards.detach(), 
        predicted_values.detach(), 
        target_values.detach(), 
        advantages.detach()
    )
