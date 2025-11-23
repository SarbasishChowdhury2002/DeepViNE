# DeepViNE: Deep Reinforcement Learning for Virtual Network Embedding
### 🧠 Intelligent VNE using Dueling DQN + CNN-based State Encoding

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red.svg)
![NetworkX](https://img.shields.io/badge/NetworkX-GraphModeling-yellow.svg)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen.svg)

---

## 📘 Overview

**DeepViNE** is a Deep Reinforcement Learning (DRL)–based framework that solves the  
**Virtual Network Embedding (VNE)** problem — an NP-hard resource allocation challenge in cloud and virtualized networks.

This is a **from-scratch reimplementation** of the DeepViNE architecture using Python + PyTorch, featuring:

- 🖼️ **3-Channel (CPU, Occupancy, Feasibility) Image Encoder**
- 🎯 **Pointer-Based Action Space (9 actions only)**
- 🧠 **Dueling Deep Q-Network (DDQN)**
- 🔀 **k-Shortest-Path Bandwidth-Aware Routing**
- 🌐 **NetworkX-based Substrate + VN Modeling**
- 📊 **Reward Tracking, Baseline Comparison & Performance Metrics**

The model learns to embed virtual networks efficiently, outperforming deterministic heuristics.

---

## 📁 Project Structure

DeepViNE/
│
├── env.py # Environment: substrate graph, VN generator, state encoder
├── agent.py # Dueling DQN agent with CNN
├── replay.py # Replay buffer implementation
├── run_train.py # Training loop and evaluation
│
├── utils/ # Helper modules
├── models/ # Saved trained weights
├── results/ # Reward curves, performance plots
│
└── README.md # Project documentation

---

## 🧩 Virtual Network Embedding (VNE) Problem

Given:

- A **Physical Network (PN)** with CPU + Bandwidth capacities  
- Multiple **Virtual Network (VN)** requests  
- Each VN contains virtual nodes + virtual links  

**Goal →** Embed each VN node and link onto the PN while satisfying:

- Node CPU constraints  
- Link bandwidth constraints  
- Connectivity constraints  
- Resource availability over time  

VNE is NP-hard due to joint node–link multi-resource optimization.

---

## 🧠 DeepViNE Architecture

### 🔹 1. 3-Channel CNN State Encoding

The PN is converted into a **3×H×W tensor**, where:

| Channel | Description |
|--------|-------------|
| 1 | Normalized CPU availability |
| 2 | Occupancy mask |
| 3 | Feasibility mask |

This allows CNNs to automatically learn spatial + resource relationships.

---

### 🔹 2. Pointer-Based Action Space (Fixed 9 Actions)

Physical Pointer: ↑ ↓ ← →
Virtual Pointer: ↑ ↓ ← →
Embedding Action: ●


Benefits:
- Constant action size (independent of network size)
- Easier learning
- Natural movement over the grid

---

### 🔹 3. Dueling Deep Q-Network (DDQN)

CNN → Value Stream (V)
→ Advantage Stream (A)
→ Combined Q-values


Improvements:
- Better state-value estimation
- Efficient action discrimination
- Stable convergence

---

### 🔹 4. k-Shortest Path Link Embedding

Each virtual link is embedded by:

Generate k shortest paths → check bandwidth → allocate → update resources


Uses NetworkX for graph operations.

---

## ⚙️ Installation

### Clone Repository

git clone https://github.com/<your-username>/DeepViNE.git
cd DeepViNE
Install Dependencies

pip install -r requirements.txt
Or manually install:


pip install torch networkx numpy matplotlib tqdm
🚀 How to Run
Train the Agent

python run_train.py
Outputs include:

Reward curve (training performance)

Baseline comparisons

Saved model weights

📊 Results & Performance
✔ Reward Curve
Shows clean convergence as the DDQN agent learns.

✔ Baseline Comparison
DeepViNE is compared against:

Random

FirstFit

BestFit

GRC

NeuroViNE

✔ Key Observations
Higher VN acceptance ratio

Lower blocking probability

Higher revenue

Better CPU & link utilization

Lower substrate fragmentation

🏁 Conclusion
This project successfully implements a full DRL-based VNE system.
DeepViNE learns long-term resource-aware embedding strategies that outperform classical heuristics and provide higher overall network efficiency.

🔮 Future Scope
Replace CNN + grid with Graph Neural Networks (GNNs)

Add dynamic VN arrivals/departures

Joint node–link embedding (instead of sequential)

QoS-aware embedding (latency, jitter, reliability)

Real-time deployment in cloud/edge orchestrators

👥 Contributors
Sarbasish Chowdhury (252IS033)
Kunal Lagad (252IS019)
Course: Next Generation Cloud Architecture (CS741)
Guide: Dr. Sourav Kanti Addya, NITK Surathkal
