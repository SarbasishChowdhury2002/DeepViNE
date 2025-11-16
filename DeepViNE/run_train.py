# run_train.py – Clean, Stable, Stage-2 Compatible Training Script

import os
import random
import numpy as np
import torch
from tqdm import trange

from configs import *
from env import DeepViNEEnv
from agent import DQNAgent
from utils import plot_reward_curve, plot_blocking_bar
from baselines import random_embedding, firstfit_embedding, bestfit_embedding

CHECKPOINT_LAST = os.path.join(RESULTS_DIR, "model_last.pt")


# ----------------------------------------------------------
# BASELINE EVALUATION
# ----------------------------------------------------------
def evaluate_baselines(num_runs=50, vn_requests=30):
    baselines = {
        'Random': random_embedding,
        'FirstFit': firstfit_embedding,
        'BestFit': bestfit_embedding
    }

    results = {k: 0 for k in baselines}

    for name, func in baselines.items():
        blocked = 0
        for _ in range(num_runs):
            env = DeepViNEEnv()
            env.reset(full=True)
            for _ in range(vn_requests):
                env.reset(full=False)   # new VN, same PN
                success = func(env)
                if not success:
                    blocked += 1
        results[name] = blocked / (num_runs * vn_requests)

    return results


# ----------------------------------------------------------
# TRAIN FUNCTION (FIXED, CLEAN, SAFE)
# ----------------------------------------------------------
def train():
    # Seeds
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Build agent
    agent = DQNAgent(device=DEVICE)

    # ----------------------------------------
    # LOAD STAGE-1 MODEL (Important for Stage-2)
    # ----------------------------------------
    if os.path.exists("results/model_last.pt"):
        try:
            agent.load("results/model_last.pt")
            print("[INFO] Loaded Stage-1 pretrained model")
        except Exception as e:
            print("[WARN] Could not load Stage-1 model:", e)

    # ----------------------------------------
    # RESUME TRAINING FROM CHECKPOINT (optional)
    # ----------------------------------------
    if os.path.exists(CHECKPOINT_LAST):
        try:
            agent.load(CHECKPOINT_LAST)
            print("[INFO] Resumed from checkpoint:", CHECKPOINT_LAST)
        except Exception as e:
            print("[WARN] Failed to load last checkpoint:", e)

    episode_rewards = []
    total_steps = 0

    print("\n[INFO] Starting DeepViNE Training (multi-VN per episode)...\n")

    # ----------------------------------------
    # TRAINING LOOP
    # ----------------------------------------
    for episode in trange(NUM_EPISODES, desc="Episodes"):
        env = DeepViNEEnv()
        env.reset(full=True)
        ep_reward = 0.0

        # Multiple VN requests per PN
        for req in range(VN_REQUESTS_PER_EPISODE):
            state = env.reset(full=False)
            done = False
            steps = 0

            while not done and steps < MAX_STEPS_PER_VN:
                action = agent.select_action(state, episode)
                next_state, reward, done, _ = env.step(action)

                agent.replay.add(state, action, reward, next_state, done)
                agent.optimize_model()

                state = next_state
                ep_reward += reward
                steps += 1
                total_steps += 1

        episode_rewards.append(ep_reward)

        # Save checkpoints every 500 episodes
        if episode > 0 and episode % 500 == 0:
            ckpt_path = os.path.join(RESULTS_DIR, f"model_ep{episode}.pt")
            agent.save(ckpt_path)
            print(f"[Checkpoint] Saved model at Episode {episode}")

        # Always update resumable checkpoint
        torch.save(agent.policy_net.state_dict(), CHECKPOINT_LAST)

    # Save final model
    agent.save(os.path.join(RESULTS_DIR, "model_final.pt"))

    # Save reward curve
    plot_reward_curve(episode_rewards)

    return agent, episode_rewards


# ----------------------------------------------------------
# RL AGENT EVALUATION
# ----------------------------------------------------------
def evaluate_agent(agent, num_tests=50, vn_requests=30):
    blocked = 0
    total_revenue = 0.0

    for _ in range(num_tests):
        env = DeepViNEEnv()
        env.reset(full=True)

        for _ in range(vn_requests):
            env.reset(full=False)
            state = env._get_state()
            done = False
            steps = 0

            while not done and steps < MAX_STEPS_PER_VN:
                action = agent.select_action(state, episode=NUM_EPISODES+1)
                next_state, reward, done, _ = env.step(action)
                state = next_state
                steps += 1

            # check VN success
            if len(env.embedded_map) < env.current_vn.number_of_nodes():
                blocked += 1
            else:
                total_revenue += sum(env.vn_cpu.values())

    blocking_prob = blocked / (num_tests * vn_requests)
    avg_revenue = total_revenue / max(1, (num_tests * vn_requests - blocked))

    return blocking_prob, avg_revenue


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
if __name__ == "__main__":
    agent, rewards = train()

    print("\n[INFO] Evaluating baselines...")
    baseline_results = evaluate_baselines(num_runs=200, vn_requests=50)
    print("Baseline blocking probs:", baseline_results)

    print("\n[INFO] Evaluating agent...")
    blocking_prob, avg_revenue = evaluate_agent(agent, num_tests=200, vn_requests=50)
    print(f"DeepViNE blocking_prob = {blocking_prob:.3f}, avg_revenue={avg_revenue:.2f}")

    names = list(baseline_results.keys()) + ["DeepViNE"]
    vals = [baseline_results[n] for n in baseline_results] + [blocking_prob]

    plot_blocking_bar(names, vals)
    print("Plots saved to results/")
