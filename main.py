import gymnasium as gym
from src.models.value import ValueEstimator
from src.models.policy import Policy
from src.models.agent import Agent

from src.envs.collect_data import collect_rollouts

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.metrics.calculate_accuracy import combined_loss
from src.metrics.record_video import record_episode

import wandb

torch.autograd.set_detect_anomaly(True, check_nan=False)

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
MSE_COEF = 0.5
ENTROPY_COEF = 0.01

wandb.init(project="ppo-lunarlander", config={
    "n_updates": N_UPDATES,
    "n_epochs": N_EPOCHS,
    "n_agents": N_AGENTS,
    "minibatch_size": MINIBATCH_SIZE,
    "n_timesteps": N_TIMESTEPS,
    "lr": LEARNING_RATE
})

envs = gym.make_vec(
    "LunarLander-v3", 
    num_envs=N_AGENTS, 
    vectorization_mode="sync",
    vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

agent: Agent = Agent(STATE_DIM, ACTION_DIM).to(device)
if True:
    checkpoint = torch.load("checkpoints/checkpoint_BEST_SO_FAR.pt", map_location="cuda")
    agent.load_state_dict(state_dict=checkpoint["agent_model_state_dict"])

optimizer = AdamW(agent.parameters(), lr=LEARNING_RATE)

total_steps = N_UPDATES * N_EPOCHS * (N_AGENTS * N_TIMESTEPS // MINIBATCH_SIZE)
scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

step = 0
best_reward = -1e9
for i in range(N_UPDATES):
    states, actions_taken, action_logprobs, rewards, predicted_values, target_values, advantages = collect_rollouts(envs, agent, state_dim=STATE_DIM, n_timesteps=N_TIMESTEPS)
    mean_episode_reward = rewards.sum(dim=1).mean().item()
    wandb.log({"reward/mean_episode": rewards.sum(dim=1).mean().item()}, step=step)
    
    # if mean_episode_reward > best_reward:
    #     best_reward = mean_episode_reward
    #     ENTROPY_COEF = max(0.001, ENTROPY_COEF * 0.8)
        
    B, T, _ = states.shape
    
    # Time to train!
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

            mb_advantages_normalized = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
            clip_loss, mse_loss, entropy_loss = combined_loss(
                policy_new=mb_new_action_logprobs,
                policy_old=mb_action_logprobs,
                predicted_values=mb_new_values.squeeze(-1),
                target_values=mb_target_values,
                advantages=mb_advantages_normalized,
                c_1 = MSE_COEF,
                c_2 = ENTROPY_COEF
            )
            
            loss = clip_loss + mse_loss + entropy_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=0.5)
            optimizer.step()
            scheduler.step()
            
            if step % REPORT_EVERY_N_STEPS == 0:
                wandb.log({
                    "loss/clip": clip_loss.item(),
                    "loss/mse": mse_loss.item(),
                    "loss/entropy": entropy_loss.item(),
                    "loss/total": loss.item(),
                    "advantages/mean": mb_advantages.mean().item(),
                    "advantages/std": mb_advantages.std().item(),
                    "lr": scheduler.get_last_lr()[-1],
                    "loss/entropy_coef": ENTROPY_COEF,
                }, step=step)
                
            if step % RECORD_EP_EVERY_N_STEPS == 0:
                record_episode(agent, "videos", step=step)
                
            if step % CHECKPOINT_EVERY_N_STEPS == 0:
                torch.save({
                    'agent_model_state_dict': agent.state_dict(),
                    'policy_step': step,
                    'clip_loss': clip_loss.detach(),
                    'mse_loss': mse_loss.detach(),
                    'entropy_loss': entropy_loss.detach()
                }, f'checkpoints/checkpoint_{step}.pt')
            
            step += 1

    
torch.save({
    'agent_model_state_dict': agent.state_dict()
}, f'checkpoints/checkpoint_FINAL_FINETUNED_3.pt')

envs.close()
wandb.finish()