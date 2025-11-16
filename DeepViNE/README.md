# DeepViNE – Deep Reinforcement Learning for Virtual Network Embedding

This repository implements **DeepViNE (Deep Virtual Network Embedding)** — a Deep Reinforcement Learning (DRL) approach that automatically learns to map Virtual Networks (VNs) onto a Physical Network (PN) using a CNN-based Dueling Deep Q-Network (DQN).

It reproduces and simplifies the core ideas from *DeepViNE (IEEE INFOCOM 2019)*, making it runnable on a single GPU or CPU.

---

## 🧠 Project Overview
- **Goal:** Automate Virtual Network Embedding (VNE) using Deep Reinforcement Learning.  
- **Core Idea:** Represent the PN and VN as 3D image tensors → extract features using CNN → use DQN agent to learn optimal embedding actions.  
- **Agent:** CNN-based Dueling DQN (PyTorch).  
- **Environment:** Simulated in NetworkX as a grid-based physical network with dynamic VN requests.

---

## 🧰 Technologies Used
- **Language:** Python 3.9+
- **Libraries:** PyTorch, NetworkX, NumPy, Matplotlib, TQDM
- **Concepts:** Deep Reinforcement Learning (DQN), CNN, Experience Replay, ε-Greedy Exploration

---

## ⚙️ Installation

1. Clone the repository or copy the folder:
   ```bash
   git clone https://github.com/SarbasishChowdhury2002/DeepViNE.git
   cd DeepViNE

2. Install dependencies:
   pip install -r requirements.txt