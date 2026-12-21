# PPO From Scratch

<p align="center">
  <img src="https://github.com/user-attachments/assets/f5ee40dc-bada-44e3-93cb-22731ab68d12" alt="hi" width="600" height="400">
</p>

### Overview
---
This repository contains a reimplementation of [Proximal Policy Optimization](https://arxiv.org/pdf/1707.06347) using PyTorch and Gymnasium as the only dependencies. While you can probably find myriad reimplementations, my hope is that the most useful part is the pitfalls section below, so check that out.

### Code Structure
---
```text
ppo_from_scratch/
├── README.md
├── requirements.txt
├── train.py          # Training entry point
├── ppo.py            # PPO implementation
├── models.py         # Actor and critic networks
├── buffer.py         # Rollout storage and advantage calculation
└── utils.py          # Environment and training helpers
```

### Training
---
To train the model, simply run:
```bash
uv run main.py
```

The training should begin shortly after. To configure what project W&B writes to, see `main.py:37`


### Inference
--- 
To run a pretrained model (included in `checkpoints`), run:
```bash
uv run inference.py
```

An interactive gym session should start, and the agent should start playing.


### Common pitfalls, implementation details and tradeoffs
---

For relevant implementation details see the extremely helpful [37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/).
In addition, I've included some of my own implementation details/common mistakes below in case it's of any use:

### Pitfalls
--- 
1. **The $\theta_{new}$ term in the log-ratio needs to be the log-probability of the _old_ actions evaluated under the _new_ policy distribution.**

This can be easy to miss, and an annoying mistake I ran into. I had code like this:

```python
agent = Agent() # The PPO agent (contains policy and value network)

action_dist, actions_taken = agent(state)
action_logprobs = action_dist.log_prob(actions_taken)

# ... Sometime later, during update

for n in range(N_EPOCHS):
    mb_action_dist, mb_actions_taken = agent(mb_state)
    mb_action_logprobs = mb_action_dist.log_prob(mb_actions_taken) # Wrong! Needs to be log_prob(actions_taken)
```

This leads to wierd results where the network looks like its learning nothing. To spot this, I plotted the KL divergence between 
the two policy distributions, as well as monitored the entropy (using `action_dist.entropy().mean()` since `action_dist` is a `torch.distributions.Categorical`)


2. **You may need to use different networks, different optimizers, or different gradient clipping for your actor/critic**

This one is extremely tough to find, because again, it just looks like nothing is happening. The key diagnosis here is looking at the different magnitudes of clip vs MSE losses. Take my case, for example:

- I verified that gradients were flowing back to both policy and value networks (do this if first if you haven't yet)
- I verified that my loss terms were being calculated correctly.

But the thing that caught my eye was the magnitude between the value loss and the policy loss. Since the clip loss is clipped to be under $0.2 * A_t$, but no clipping exists for the value network loss, I was in a situation where the value loss was dominating the gradients. The MSE loss was ~170 and the clip loss was < 1. So the gradient flow to the policy was almost zero. 

The key here was to separate the `clip_grad_norm_` calls I was making. If you use the same clip for the entire parameter set, then the gradient norm would be huge, and the ratios used to normalize the gradients would be tiny, further hurting the policy network's ability to learn. The fix is to separate optionally the optimizer, but definetely the `clip_grad_norm_` calls. So it should look something like this:

```python
agent = Agent()

torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 0.5)
torch.nn.utils.clip_grad_norm_(agent.value.parameters(), 0.5)
```

