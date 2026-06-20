import gymnasium as gym
from src.models.value import ValueEstimator
from src.models.policy import Policy

from src.envs.collect_data import collect_rollouts

import torch
from torch.optim import AdamW
from src.metrics.calculate_accuracy import combined_loss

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
policy_optimizer = AdamW(policy.parameters(), lr=1e-4)
value_optimizer = AdamW(value.parameters(), lr=1e-4)
step = 0

for i in range(N_UPDATES):
    states, actions, rewards, predicted_values, target_values, advantages = collect_rollouts(envs, policy, value)
    
    # Time to train!
    for i in range(N_EPOCHS):
        new_policy = policy(states)
        new_values = value(states)
        
        loss: torch.Tensor = combined_loss(
            policy_new=new_policy,
            policy_old=actions,
            predicted_values=new_values,
            target_values=target_values,
            advantages=advantages
        )
        
        policy_optimizer.zero_grad()
        value_optimizer.zero_grad()
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
        torch.nn.utils.clip_grad_norm_(value.parameters(), max_norm=0.5)
        policy_optimizer.step()
        value_optimizer.step()
        step += 1
        

        if step % CHECKPOINT_EVERY_N_STEPS == 0:
            torch.save({
                'policy_model_state_dict': policy.state_dict(),
                'policy_optimizer_state_dict': policy_optimizer.state_dict(),
                'value_model_state_dict': value.state_dict(),
                'value_optimizer_state_dict': value_optimizer.state_dict(),
                'policy_step': step,
                'loss': loss,
            }, f'checkpoints/checkpoint_{step}.pt')



    
    