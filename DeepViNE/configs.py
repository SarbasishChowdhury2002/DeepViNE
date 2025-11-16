# configs.py - DeepViNE tuned configuration (stage-ready)
import os
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ----------------------------
# PHYSICAL NETWORK (PN)
# ----------------------------
GRID_SIZE = 10          # 10x10 physical network (100 nodes) -- larger network as in paper-scale experiments
PN_CPU_LOW = 60
PN_CPU_HIGH = 140
PN_BW_LOW = 60
PN_BW_HIGH = 150

# ----------------------------
# VIRTUAL NETWORK (VN)
# ----------------------------
# Use VN_SIZE = 3 (3x3) for stage-2, but you can vary for experiments
VN_SIZE = 3
VN_CPU_LOW = 5
VN_CPU_HIGH = 30
VN_BW_LOW = 3
VN_BW_HIGH = 20

# ----------------------------
# RL / TRAINING CONFIG
# ----------------------------
NUM_EPISODES = 4000
MAX_STEPS_PER_VN = 800
VN_REQUESTS_PER_EPISODE = 10   # number of VN arrivals per episode, change for curriculum

REPLAY_CAPACITY = 50000
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-4
TARGET_UPDATE_FREQ = 1000      # steps
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 2500               # episodes for decay
SEED = 42

# ----------------------------
# AGENT / MODEL
# ----------------------------
INPUT_CHANNELS = 3   # image channels (state encoding)
ACTION_SIZE = 9      # 8 moves + 1 embed

# ----------------------------
# Device
# ----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
