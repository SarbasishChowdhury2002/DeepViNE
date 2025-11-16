# agent.py - Dueling DQN CNN + DQNAgent wrapper
import random
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque, namedtuple
from configs import *

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

# ---------------------------
# Replay Buffer
# ---------------------------
class ReplayBuffer:
    def __init__(self, capacity=REPLAY_CAPACITY):
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)

    def add(self, s, a, r, ns, d):
        self.memory.append(Transition(s, a, r, ns, d))

    def sample(self, batch_size=BATCH_SIZE):
        batch = random.sample(self.memory, min(batch_size, len(self.memory)))
        return batch

    def __len__(self):
        return len(self.memory)

# ---------------------------
# Dueling CNN model
# ---------------------------
class DuelingDQN(nn.Module):
    def __init__(self, in_channels=INPUT_CHANNELS, action_size=ACTION_SIZE):
        super(DuelingDQN, self).__init__()
        # conv layers
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)

        # compute flattened size: expect GRID_SIZE x GRID_SIZE feature maps
        conv_out_size = 128 * GRID_SIZE * GRID_SIZE

        # value stream
        self.fc_v1 = nn.Linear(conv_out_size, 512)
        self.fc_v2 = nn.Linear(512, 1)

        # advantage stream
        self.fc_a1 = nn.Linear(conv_out_size, 512)
        self.fc_a2 = nn.Linear(512, action_size)

    def forward(self, x):
        # x: (batch, channels, H, W)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = x.view(x.size(0), -1)  # flatten

        v = F.relu(self.fc_v1(x))
        v = self.fc_v2(v)

        a = F.relu(self.fc_a1(x))
        a = self.fc_a2(a)

        q = v + (a - a.mean(dim=1, keepdim=True))
        return q

# ---------------------------
# Agent wrapper
# ---------------------------
class DQNAgent:
    def __init__(self, device=DEVICE):
        self.device = torch.device(device)
        self.policy_net = DuelingDQN().to(self.device)
        self.target_net = DuelingDQN().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.replay = ReplayBuffer()
        self.steps_done = 0

    def select_action(self, state, episode):
        # state: numpy array (C,H,W)
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * episode / EPS_DECAY)
        self.steps_done += 1
        if random.random() > eps_threshold:
            self.policy_net.eval()
            with torch.no_grad():
                s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                q = self.policy_net(s)
                action = int(q.argmax(dim=1).item())
            self.policy_net.train()
            return action
        else:
            return random.randrange(ACTION_SIZE)

    def optimize_model(self):
        if len(self.replay) < BATCH_SIZE:
            return None
        batch = self.replay.sample(BATCH_SIZE)
        batch = Transition(*zip(*batch))

        # prepare tensors
        state_batch = torch.tensor(np.stack(batch.state), dtype=torch.float32, device=self.device)
        action_batch = torch.tensor(batch.action, dtype=torch.long, device=self.device).unsqueeze(1)
        reward_batch = torch.tensor(batch.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_state_batch = torch.tensor(np.stack(batch.next_state), dtype=torch.float32, device=self.device)
        done_batch = torch.tensor(batch.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        # current Q
        q_values = self.policy_net(state_batch).gather(1, action_batch)

        # next state values using target network
        with torch.no_grad():
            next_q_values = self.target_net(next_state_batch).max(1)[0].unsqueeze(1)
            target_q = reward_batch + (1.0 - done_batch) * (GAMMA * next_q_values)

        loss = F.mse_loss(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10)
        self.optimizer.step()

        # soft update target network periodically
        if self.steps_done % TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        if not os.path.exists(path):
            return
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())
