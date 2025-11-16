# replay.py – Experience Replay Buffer for DeepViNE
# Author: Sarbasish Chowdhury (NITK Surathkal)
# ----------------------------------------------------
# Stores (state, action, reward, next_state, done) tuples.
# Allows random sampling of batches for DQN training.
# ----------------------------------------------------

import random
from collections import deque, namedtuple
import numpy as np

# Named tuple to hold one transition
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))


class ReplayBuffer:
    """
    Experience Replay Buffer:
    -------------------------
    - Stores past transitions up to fixed capacity
    - Samples random mini-batches for training
    - Used by the DQNAgent in agent.py
    """

    def __init__(self, capacity: int):
        """
        Initialize a new replay buffer.
        :param capacity: maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        """Store a new experience tuple in the buffer."""
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """
        Randomly sample a batch of transitions from the buffer.
        Returns numpy arrays ready to convert into PyTorch tensors.
        """
        batch = random.sample(self.buffer, batch_size)

        # Stack states and next states into arrays
        states = np.stack([t.state for t in batch])
        actions = np.array([t.action for t in batch], dtype=np.int64)
        rewards = np.array([t.reward for t in batch], dtype=np.float32)
        next_states = np.stack([t.next_state for t in batch])
        dones = np.array([t.done for t in batch], dtype=np.uint8)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        """Return the current size of the replay buffer."""
        return len(self.buffer)
