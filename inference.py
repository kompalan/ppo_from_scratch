import gymnasium as gym
from src.models.agent import Agent

import torch

STATE_DIM = 8
ACTION_DIM = 4
env = gym.make("LunarLander-v3", render_mode="human")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

agent: Agent = Agent(STATE_DIM, ACTION_DIM).to(device)
if True:
    checkpoint = torch.load("checkpoints/checkpoint_7000.pt", map_location="cuda")
    agent.load_state_dict(state_dict=checkpoint["agent_model_state_dict"])
state, _ = env.reset(seed=1234)
done = False
total_reward = 0.0
while not done:
    with torch.no_grad():
        state_tensor = torch.tensor(state, dtype=torch.float32).to(device).unsqueeze(0)
        _, action, _, _ = agent(state_tensor)
        
    state, reward, terminated, truncated, _ = env.step(action.item())
    total_reward += float(reward)
    done = terminated or truncated

print(f"Total Reward: {total_reward}")
input("Waiting for any key...")
env.close()