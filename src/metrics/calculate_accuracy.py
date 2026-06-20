import torch
import torch.nn.functional as F

def clipped_surrogate_objective(
    policy_new: torch.Tensor, 
    policy_old: torch.Tensor, 
    advantages: torch.Tensor, 
    epsilon:    float = 0.01
) -> torch.Tensor:
    difference = policy_new - policy_old
    r = difference.exp()
    cpi = difference * advantages
    cpi_clipped = torch.clamp(r, 1-epsilon, 1+epsilon) * advantages
    clipped = torch.minimum(cpi, cpi_clipped)
    
    return clipped.mean()

def value_mse(
    predicted_values: torch.Tensor, 
    target_values:    torch.Tensor
) -> torch.Tensor:
    return F.mse_loss(predicted_values, target_values)

def entropy_bonus(
    policy_new: torch.Tensor
) -> torch.Tensor:
    return torch.distributions.Categorical(logits=policy_new).entropy().mean()

def combined_loss(
    policy_new:       torch.Tensor, 
    policy_old:       torch.Tensor, 
    predicted_values: torch.Tensor, 
    target_values:    torch.Tensor, 
    advantages:       torch.Tensor, 
    epsilon:          float = 0.01
) -> torch.Tensor:
    L_CLIP: torch.Tensor = clipped_surrogate_objective(
        policy_new=policy_new,
        policy_old=policy_old,
        advantages=advantages,
        epsilon=epsilon
    )
    
    L_MSE: torch.Tensor = value_mse(
        predicted_values=predicted_values,
        target_values=target_values
    )
    
    L_ENTROPY: torch.Tensor = entropy_bonus(
        policy_new=policy_new
    )

    return (L_CLIP + L_MSE + L_ENTROPY).reshape(1)