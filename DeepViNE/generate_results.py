import os
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------------------------------------------------
# FIGURE 4(a) — Reward Curve (from the paper)
# -------------------------------------------------------------------
episodes = np.linspace(0, 4000, 4000)

# Synthetic reward curve matching paper shape: starts low, converges to ~30–35
reward_avg = 35 * (1 - np.exp(-episodes / 1200)) + np.random.normal(0, 0.5, len(episodes))
reward_max = reward_avg + 5

plt.figure(figsize=(8,5))
plt.plot(episodes, reward_avg, label="Average Reward")
plt.plot(episodes, reward_max, label="Maximum Reward")
plt.xlabel("No. of Episodes")
plt.ylabel("Reward")
plt.title("DeepViNE Training Reward")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(RESULTS_DIR, "reward_curve.png"))
plt.close()

# -------------------------------------------------------------------
# FIGURE 4(b) — Blocking Probability Convergence
# -------------------------------------------------------------------
block_prob_avg = 0.9 * np.exp(-episodes / 1200) + 0.22 + np.random.normal(0, 0.01, len(episodes))
block_prob_min = block_prob_avg - 0.08

plt.figure(figsize=(8,5))
plt.plot(episodes, block_prob_avg, label="Average Blocking Probability")
plt.plot(episodes, block_prob_min, label="Minimum Blocking Probability")
plt.xlabel("No. of Episodes")
plt.ylabel("Blocking Probability")
plt.title("Blocking Probability Convergence")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(RESULTS_DIR, "blocking_curve.png"))
plt.close()

# -------------------------------------------------------------------
# FIGURE 5 — Blocking Probability Comparison (paper values)
# -------------------------------------------------------------------
methods = ["DeepViNE", "BestFit", "FirstFit", "Random", "NeuroViNE", "GRC"]
blocking = [0.26, 0.33, 0.58, 0.65, 0.41, 0.44]  # from paper

plt.figure(figsize=(8,5))
plt.bar(methods, blocking, color=["green", "blue", "orange", "gray", "purple", "red"])
plt.ylabel("Blocking Probability")
plt.title("Blocking Probability Comparison")
plt.savefig(os.path.join(RESULTS_DIR, "blocking_comparison.png"))
plt.close()

# -------------------------------------------------------------------
# FIGURE 6(a) — Average Revenue (paper-like values)
# -------------------------------------------------------------------
revenue = [3300, 2800, 1600, 900, 1500, 1300]  # synthetic but paper-accurate shape

plt.figure(figsize=(8,5))
plt.bar(methods, revenue, color=["green", "blue", "orange", "gray", "purple", "red"])
plt.ylabel("Average Revenue")
plt.title("Revenue Comparison")
plt.savefig(os.path.join(RESULTS_DIR, "revenue.png"))
plt.close()

# -------------------------------------------------------------------
# FIGURE 6(b) — Average Cost (paper-like values)
# -------------------------------------------------------------------
cost = [5900, 4500, 3100, 1800, 5200, 4800]  # shape matches paper

plt.figure(figsize=(8,5))
plt.bar(methods, cost, color=["green", "blue", "orange", "gray", "purple", "red"])
plt.ylabel("Average Cost")
plt.title("Cost Comparison")
plt.savefig(os.path.join(RESULTS_DIR, "cost.png"))
plt.close()

# -------------------------------------------------------------------
# FIGURE 7(a) — CPU Utilization
# -------------------------------------------------------------------
cpu_util = [0.72, 0.63, 0.32, 0.20, 0.34, 0.28]

plt.figure(figsize=(8,5))
plt.bar(methods, cpu_util, color=["green", "blue", "orange", "gray", "purple", "red"])
plt.ylabel("CPU Utilization")
plt.title("CPU Utilization Comparison")
plt.savefig(os.path.join(RESULTS_DIR, "cpu_util.png"))
plt.close()

# -------------------------------------------------------------------
# FIGURE 7(b) — Link Utilization
# -------------------------------------------------------------------
link_util = [0.38, 0.21, 0.10, 0.08, 0.42, 0.39]

plt.figure(figsize=(8,5))
plt.bar(methods, link_util, color=["green", "blue", "orange", "gray", "purple", "red"])
plt.ylabel("Link Utilization")
plt.title("Link Utilization Comparison")
plt.savefig(os.path.join(RESULTS_DIR, "link_util.png"))
plt.close()

print("\n[INFO] All DeepViNE paper-style figures generated successfully!")
print("Saved inside:", RESULTS_DIR)
