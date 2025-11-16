# test_run.py
from env import DeepViNEEnv
from model import DuelingDQN
from configs import DEVICE
import torch

# Env test
env = DeepViNEEnv()
state = env.reset()
print('State shape:', state.shape)  # expecting (3, GRID_SIZE, GRID_SIZE)

# Model test
model = DuelingDQN().to(DEVICE)
import torch
dummy = torch.randn(1, 3, 5, 5).to(DEVICE)
q = model(dummy)
print('Q-values shape:', q.shape)   # expecting (1, 9)
