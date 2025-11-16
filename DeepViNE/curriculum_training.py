# curriculum_training.py
# Auto curriculum: Stage-1 warmup -> Stage-2 full training (4000 episodes)
# Option 1: PN = 7x7 (Kaggle-friendly)
#
# Usage:
#   Place this file into /kaggle/working/DeepViNE/
#   In a notebook cell run:
#     !python /kaggle/working/DeepViNE/curriculum_training.py

import os
import sys
import time
import importlib
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------
# Stage 1: Fast warmup
# -------------------------
STAGE1 = {
    "GRID_SIZE": 5,               # small PN (fast)
    "PN_CPU_LOW": 80,
    "PN_CPU_HIGH": 140,
    "PN_BW_LOW": 80,
    "PN_BW_HIGH": 140,
    "VN_SIZE": 2,                 # small VN
    "VN_CPU_LOW": 3,
    "VN_CPU_HIGH": 12,
    "VN_BW_LOW": 2,
    "VN_BW_HIGH": 8,
    "NUM_EPISODES": 1200,        # fast warmup length
    "VN_REQUESTS_PER_EPISODE": 3,
    "MAX_STEPS_PER_VN": 300,
    "BATCH_SIZE": 64,
    "LR": 1e-4,
    "SEED": 42
}

# -------------------------
# Stage 2: Full training (4000 episodes) optimized for Kaggle
# Option 1: PN = 7x7 (balanced)
# We set parameters so per-episode time is small while still training 4000 episodes.
# -------------------------
STAGE2 = {
    "GRID_SIZE": 7,               # Option 1 chosen by you
    "PN_CPU_LOW": 60,
    "PN_CPU_HIGH": 120,
    "PN_BW_LOW": 60,
    "PN_BW_HIGH": 130,
    "VN_SIZE": 3,
    "VN_CPU_LOW": 5,
    "VN_CPU_HIGH": 25,
    "VN_BW_LOW": 3,
    "VN_BW_HIGH": 15,
    "NUM_EPISODES": 4000,        # full training as you requested
    "VN_REQUESTS_PER_EPISODE": 4, # moderate request count to lower time per episode
    "MAX_STEPS_PER_VN": 250,     # reduced from 800 to 250 to speed up while preserving learning
    "BATCH_SIZE": 64,
    "LR": 1e-4,
    "SEED": 42
}

# -------------------------
# Helper: write configs.py from dictionary
# -------------------------
def write_configs(d, path=os.path.join(ROOT, "configs.py")):
    txt = f"""# Auto-generated configs.py (curriculum)
import os
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

GRID_SIZE = {d['GRID_SIZE']}
PN_CPU_LOW = {d['PN_CPU_LOW']}
PN_CPU_HIGH = {d['PN_CPU_HIGH']}
PN_BW_LOW = {d['PN_BW_LOW']}
PN_BW_HIGH = {d['PN_BW_HIGH']}

VN_SIZE = {d['VN_SIZE']}
VN_CPU_LOW = {d['VN_CPU_LOW']}
VN_CPU_HIGH = {d['VN_CPU_HIGH']}
VN_BW_LOW = {d['VN_BW_LOW']}
VN_BW_HIGH = {d['VN_BW_HIGH']}

NUM_EPISODES = {d['NUM_EPISODES']}
MAX_STEPS_PER_VN = {d['MAX_STEPS_PER_VN']}
VN_REQUESTS_PER_EPISODE = {d['VN_REQUESTS_PER_EPISODE']}

REPLAY_CAPACITY = 50000
BATCH_SIZE = {d['BATCH_SIZE']}
GAMMA = 0.99
LR = {d['LR']}
TARGET_UPDATE_FREQ = 1000
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 1200
SEED = {d['SEED']}

INPUT_CHANNELS = 3
ACTION_SIZE = 9

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
"""
    with open(path, "w") as f:
        f.write(txt)
    print(f"[INFO] Wrote configs to {path}")

# -------------------------
# Helper: reload project modules so new configs are active
# -------------------------
def reload_all():
    # reload core modules: configs, env, agent, run_train, utils, baselines
    import importlib, sys
    if 'configs' in sys.modules:
        importlib.reload(sys.modules['configs'])
    else:
        import configs
    time.sleep(0.05)
    for m in ['env', 'agent', 'utils', 'baselines', 'run_train']:
        if m in sys.modules:
            importlib.reload(sys.modules[m])
        else:
            try:
                importlib.import_module(m)
            except Exception:
                pass
    # small pause to ensure file system consistency
    time.sleep(0.05)
    print("[INFO] Reloaded core modules")

# -------------------------
# Run stage using run_train.train() if available
# -------------------------
def run_stage(stage_cfg, stage_name="Stage"):
    print(f"\\n===== Starting {stage_name}: GRID={stage_cfg['GRID_SIZE']} VN={stage_cfg['VN_SIZE']} EPISODES={stage_cfg['NUM_EPISODES']} =====")
    # write configs.py for this stage
    write_configs(stage_cfg)
    # copy configs to working dir (if running from dataset copy)
    reload_all()

    # call train() from run_train if present
    import run_train
    if hasattr(run_train, "train"):
        print(f"[INFO] Calling run_train.train() for {stage_name} ...")
        agent, rewards = run_train.train()
        return agent, rewards
    else:
        # fallback: run as script
        print(f"[WARN] run_train.train() not found. Executing run_train.py as subprocess for {stage_name}")
        os.system(f"python {os.path.join(ROOT, 'run_train.py')}")
        # try to create agent (best-effort); may not be usable for direct continuation
        try:
            import agent as agent_mod
            a = agent_mod.DQNAgent(device=agent_mod.DEVICE if hasattr(agent_mod, 'DEVICE') else 'cpu')
            return a, []
        except Exception:
            return None, []

# -------------------------
# Main curriculum flow
# -------------------------
def main():
    os.chdir(ROOT)
    print("[INFO] Project root:", ROOT)

    # Stage 1
    agent1, rewards1 = run_stage(STAGE1, "Stage-1 (warmup)")
    stage1_ckpt = os.path.join(RESULTS_DIR, "model_stage1.pt")
    try:
        if agent1 is not None:
            agent1.save(stage1_ckpt)
            print(f"[INFO] Saved Stage-1 model to {stage1_ckpt}")
    except Exception as e:
        print("[WARN] Could not save Stage-1 model:", e)

    # Stage 2: write configs and reload
    print("\\n[INFO] Switching to Stage-2 (full training, 4000 episodes) ...")
    write_configs(STAGE2)
    reload_all()

    # instantiate a fresh agent and try to load Stage-1 weights
    import agent as agent_mod
    agent2 = agent_mod.DQNAgent(device=agent_mod.DEVICE if hasattr(agent_mod, 'DEVICE') else 'cpu')
    if os.path.exists(stage1_ckpt):
        try:
            agent2.load(stage1_ckpt)
            print("[INFO] Loaded Stage-1 weights into Stage-2 agent")
        except Exception as e:
            print("[WARN] Failed to load Stage-1 weights into agent2:", e)

    # Now call run_train.train() for Stage-2 (full training)
    import run_train
    if hasattr(run_train, "train"):
        print("[INFO] Starting Stage-2 training via run_train.train() ...")
        # run_train.train() will need to create its own agent. If run_train.train loads model_stage1.pt automatically, fine.
        # If you want run_train.train to accept an external agent, you need to adapt run_train.train signature.
        agent_final, rewards_final = run_train.train()
    else:
        print("[WARN] run_train.train() not found; executing run_train.py script for Stage-2")
        os.system(f"python {os.path.join(ROOT, 'run_train.py')}")
        agent_final = agent2
        rewards_final = []

    # Save Stage-2 final
    try:
        if agent_final is not None:
            agent_final.save(os.path.join(RESULTS_DIR, "model_stage2.pt"))
            print("[INFO] Saved Stage-2 model to results/model_stage2.pt")
    except Exception as e:
        print("[WARN] Could not save Stage-2 model:", e)

    print("\\n[INFO] Curriculum finished. Check results/ for plots and models.")

if __name__ == "__main__":
    main()
