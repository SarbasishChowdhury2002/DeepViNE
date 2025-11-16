# model.py - Compact Dueling DQN for DeepViNE
import torch
import torch.nn as nn
import torch.nn.functional as F
from configs import ACTION_SIZE, GRID_SIZE

class DuelingDQN(nn.Module):
    def __init__(self, in_channels: int = 3, grid_size: int = GRID_SIZE, num_actions: int = ACTION_SIZE):
        super(DuelingDQN, self).__init__()
        # Smaller network for 5x5 input
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        conv_out = 64 * grid_size * grid_size
        self.value_fc = nn.Sequential(
            nn.Linear(conv_out, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.adv_fc = nn.Sequential(
            nn.Linear(conv_out, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = x.float()
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        value = self.value_fc(x)    # (batch,1)
        adv = self.adv_fc(x)        # (batch, actions)
        q = value + (adv - adv.mean(dim=1, keepdim=True))
        return q
