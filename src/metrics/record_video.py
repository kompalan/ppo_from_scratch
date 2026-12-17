import gymnasium as gym
import torch
import glob, os
import wandb

def record_episode(agent, path="videos", step=0, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(env, video_folder=path, name_prefix=f"step_{step}")
    
    state, _ = env.reset()
    done = False
    ep_return = 0.0
    while not done:
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).to(device).unsqueeze(0)
            _, action, _, _, _ = agent(state_tensor)
        state, r, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated
        ep_return += float(r)
    
    env.close()

    video = sorted(glob.glob(f"{path}/step_{step}-*.mp4"), key=os.path.getmtime)[-1]
    wandb.log({"eval/video": wandb.Video(video, format="mp4"),
               "eval/return": ep_return}, step=step)