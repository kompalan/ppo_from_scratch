import pytest
from src.envs.collect_data import collect_target_values
import torch

def test_simple():
    
    # A simple test with just ones
    rewards = torch.tensor([[[1.0], [1.0], [1.0], [1.0]]])
    gamma = 0.95
    
    actual_0 = 1.0 + (gamma)*(1.0) + (gamma ** 2) * (1.0) + (gamma ** 3) * (1.0)
    actual_1 = 1.0 + (gamma)*(1.0) + (gamma ** 2) * (1.0)
    actual_2 = 1.0 + (gamma)*(1.0)
    actual_3 = 1.0
    
    actual = collect_target_values(rewards=rewards, gamma=gamma)
    expected = torch.tensor([[[actual_0], [actual_1], [actual_2], [actual_3]]])
    
    print(f"Actual:\n{actual}\nExpected:\n{expected}")
    torch.testing.assert_close(actual.reshape_as(expected), expected)
    
    
    rewards = torch.tensor([[[1.0], [1.0], [1.0], [1.0]], 
                            [[1.0], [1.0], [1.0], [1.0]]])
    gamma = 0.95
    
    actual_0 = 1.0 + (gamma)*(1.0) + (gamma ** 2) * (1.0) + (gamma ** 3) * (1.0)
    actual_1 = 1.0 + (gamma)*(1.0) + (gamma ** 2) * (1.0)
    actual_2 = 1.0 + (gamma)*(1.0)
    actual_3 = 1.0
    
    actual = collect_target_values(rewards=rewards, gamma=gamma)
    expected = torch.tensor([[[actual_0], [actual_1], [actual_2], [actual_3]], 
                             [[actual_0], [actual_1], [actual_2], [actual_3]]])
    
    print(f"Actual:\n{actual}\nExpected:\n{expected}")
    print(f"Actual Shape:\n{actual.shape}\nExpected Shape:\n{expected.shape}")
    torch.testing.assert_close(actual, expected)