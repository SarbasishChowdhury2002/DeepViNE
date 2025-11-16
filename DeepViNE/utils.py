# utils.py - plotting helpers for DeepViNE experiments
import os
import matplotlib.pyplot as plt
import numpy as np
from configs import *

def plot_reward_curve(rewards, fname=None):
    if fname is None:
        fname = os.path.join(RESULTS_DIR, "reward_curve.png")
    plt.figure(figsize=(10,5))
    plt.plot(rewards, linewidth=0.6)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Reward vs Episodes (DeepViNE Training Progress)")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"[INFO] Reward curve saved at: {fname}")

def plot_blocking_bar(names, vals, fname=None):
    if fname is None:
        fname = os.path.join(RESULTS_DIR, "blocking_comp.png")
    plt.figure(figsize=(10,5))
    xs = np.arange(len(names))
    bars = plt.bar(xs, vals, color=['gray']*(len(names)-1)+['tab:blue'])
    plt.xticks(xs, names)
    plt.ylim(0, 1)
    plt.ylabel("Blocking Probability")
    plt.title("Baseline Comparison: Blocking Probability")
    for idx, v in enumerate(vals):
        plt.text(xs[idx], v + 0.01, f"{v:.2f}", ha='center', fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"[INFO] Blocking comparison saved at: {fname}")
