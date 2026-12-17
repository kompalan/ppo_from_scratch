import pytest

import torch
from src.envs.collect_data import collect_advantages

def test_simple():
    
    # A simple test with just ones
    R = [ 1.0, 1.0, 1.0, 1.0 ]
    V = [ 2.0, 2.0, 2.0, 2.0 ]
    
    rewards = torch.tensor(R).reshape(1, 4, 1)
    predicted_values = torch.tensor(V).reshape(1, 4, 1)
    
    gamma = 1.0
    lmbda = 1.0

    A_3 = R[3] - V[3]
    A_2 = (R[2] + gamma * V[3] - V[2]) + (gamma * lmbda) * A_3
    A_1 = (R[1] + gamma * V[2] - V[1]) + (gamma * lmbda) * A_2
    A_0 = (R[0] + gamma * V[1] - V[0]) + (gamma * lmbda) * A_1
    
    expected = torch.tensor([A_0, A_1, A_2, A_3]).reshape(1, 4, 1)
    actual = collect_advantages(rewards, predicted_values, torch.zeros_like(predicted_values), predicted_values[:, -1], gamma=gamma, lmbda=lmbda)
    torch.testing.assert_close(actual, expected)
    
    
    # rewards = torch.tensor([[[1.0], [1.0], [1.0], [1.0]], 
    #                         [[1.0], [1.0], [1.0], [1.0]]])
    # gamma = 0.95
    
    # actual_0 = 1.0 + (gamma)*(1.0) + (gamma ** 2) * (1.0) + (gamma ** 3) * (1.0)
    # actual_1 = 1.0 + (gamma)*(1.0) + (gamma ** 2) * (1.0)
    # actual_2 = 1.0 + (gamma)*(1.0)
    # actual_3 = 1.0
    
    # actual = collect_target_values(rewards=rewards, gamma=gamma)
    # expected = torch.tensor([[[actual_0], [actual_1], [actual_2], [actual_3]], 
    #                          [[actual_0], [actual_1], [actual_2], [actual_3]]])
    
    # print(f"Actual:\n{actual}\nExpected:\n{expected}")
    # print(f"Actual Shape:\n{actual.shape}\nExpected Shape:\n{expected.shape}")
    # torch.testing.assert_close(actual, expected)