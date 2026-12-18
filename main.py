import gymnasium as gym
from gymnasium.wrappers.vector import RecordEpisodeStatistics, RecordVideo

from src.models.agent import Agent

from src.envs.collect_data import collect_rollouts

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.metrics.calculate_accuracy import combined_loss
from src.metrics.record_video import record_episode

import wandb
from src.metrics.utils import print_graph

torch.autograd.set_detect_anomaly(True, check_nan=False)

STATE_DIM = 8
ACTION_DIM = 4
N_UPDATES = 5000
N_EPOCHS = 4
N_AGENTS = 16
CHECKPOINT_EVERY_N_STEPS = 1000
RECORD_EP_EVERY_N_STEPS = 1000
REPORT_EVERY_N_STEPS = 1
MINIBATCH_SIZE = 256
N_TIMESTEPS = 1024
LEARNING_RATE = 2.5e-4
MSE_COEF = 0.5
ENTROPY_COEF = 0.01
FROM_STARTING_PT = "" # "checkpoints/model.pt"

def train():
    wandb.init(project="ppo-lunarlander", mode="online", config={
        "n_updates": N_UPDATES,
        "n_epochs": N_EPOCHS,
        "n_agents": N_AGENTS,
        "minibatch_size": MINIBATCH_SIZE,
        "n_timesteps": N_TIMESTEPS,
        "lr": LEARNING_RATE,
        "from_starting_pt": FROM_STARTING_PT
    })

    envs = gym.make_vec(
        "LunarLander-v3",
        num_envs=N_AGENTS, 
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
    )

    envs = RecordEpisodeStatistics(
        envs
    )

    device = "cpu"

    if torch.mps.is_available():
        device = "mps"

    print(f"Using device: {device}")

    agent: Agent = Agent(STATE_DIM, ACTION_DIM, device).to(device)

    if FROM_STARTING_PT:
        print(f"Loading existing checkpoint: {FROM_STARTING_PT}")
        checkpoint = torch.load(FROM_STARTING_PT, map_location=device)
        agent.load_state_dict(state_dict=checkpoint["agent_model_state_dict"])

    optimizer = AdamW(agent.parameters(), lr=LEARNING_RATE, eps=10e-5)
    total_steps = N_UPDATES * N_EPOCHS * (N_AGENTS * N_TIMESTEPS // MINIBATCH_SIZE)
    print(f"Total Training Steps: {total_steps}")
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    step = 0
    for i in range(N_UPDATES):
        print(f"Starting update {i}")
        states, actions_taken, action_logprobs, rewards, predicted_values, target_values, advantages = collect_rollouts(envs, agent, state_dim=STATE_DIM, n_timesteps=N_TIMESTEPS, step=step, device=device)
        mean_episode_reward = rewards.sum(dim=1).mean().item()
        wandb.log({"reward/mean_episode": rewards.sum(dim=1).mean().item()}, step=step)
        # print(mean_episode_reward)

        B, T, _ = states.shape
        
        # Time to train!
        for i in range(N_EPOCHS):        
            indices = torch.randperm(T, device=device)
            for start in range(0, T, MINIBATCH_SIZE):
                agent.train()
                optimizer.zero_grad()
                mb_idx = indices[start:start+MINIBATCH_SIZE]
                
                mb_actions, mb_new_sampled_actions, mb_new_sampled_action_logprobs, mb_new_values, mb_new_entropy = agent(states[:, mb_idx, :].squeeze(-1))
                mb_old_sampled_actions = actions_taken[:, mb_idx]
                mb_action_logprobs = action_logprobs[:, mb_idx]
                mb_target_values = target_values[:, mb_idx, :].squeeze(-1)
                mb_advantages =advantages[:, mb_idx, :].squeeze(-1)
                mb_new_action_logprobs = mb_actions.log_prob(mb_old_sampled_actions)

                mb_advantages_normalized = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                clip_loss, mse_loss, entropy_loss = combined_loss(
                    policy_new_entropy=mb_new_entropy,
                    policy_new_samples=mb_new_action_logprobs,
                    policy_old_samples=mb_action_logprobs,
                    predicted_values=mb_new_values.squeeze(-1),
                    target_values=mb_target_values,
                    advantages=mb_advantages_normalized,
                    c_1 = MSE_COEF,
                    c_2 = ENTROPY_COEF
                )
                
                loss = clip_loss + mse_loss + entropy_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), max_norm=0.5)
                torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), max_norm=0.5)              
                optimizer.step()
                # scheduler.step()

                for name, param in agent.named_parameters():
                    if param.requires_grad:
                        if param.grad is None:
                            print(f"❌ {name}: Grad is None (Disconnected graph!) (requires_grad: {param.requires_grad})")
                        else:
                            grad_mean = param.grad.abs().mean().item()
                            grad_max = param.grad.abs().max().item()

                            if grad_mean < 1e-10:
                                print(f"WARNING: {name}: grad mean={grad_mean:.3e}, grad max={grad_max:.3e}")
                    
                if step % REPORT_EVERY_N_STEPS == 0:
                    wandb.log({
                        "loss/clip": clip_loss.item(),
                        "loss/mse": mse_loss.item(),
                        "loss/entropy": mb_new_entropy,
                        "loss/total": loss.item(),
                        "loss/approx_kl": F.kl_div(mb_action_logprobs, mb_new_action_logprobs, log_target=True), # mb_action_logprobs),
                        "advantages/mean": mb_advantages.mean().item(),
                        "advantages/std": mb_advantages.std().item(),
                        "lr": scheduler.get_last_lr()[-1],
                        "loss/entropy_coef": ENTROPY_COEF,
                    }, step=step)
                    
                if step % RECORD_EP_EVERY_N_STEPS == 0:
                    record_episode(agent, "videos", step=step, device=device)
                    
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
    }, f'checkpoints/model.pt')

    envs.close()
    wandb.finish()

if __name__ == "__main__":
    train()