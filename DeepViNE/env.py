# env.py - DeepViNE environment with image encoding and k-shortest paths
import random
import numpy as np
import networkx as nx
from itertools import islice
from collections import defaultdict
from configs import *

K_PATHS = 3  # number of candidate shortest paths to check for multi-hop link mapping

class DeepViNEEnv:
    def __init__(self):
        self.grid_size = GRID_SIZE
        self.G = None
        self.available_cpu = None   # dict: pn_node -> remaining cpu
        self.current_vn = None
        self.vn_cpu = {}
        self.vn_bw = {}
        self.embedded_map = {}      # vn_node -> pn_node
        self.pointer = 0            # physical pointer index (0..N-1)
        self.step_count = 0
        self.PN_built = False
        self.all_pairs_paths = None
        self.k_paths_cache = defaultdict(dict)  # cache for k-shortest between node pairs

    # -------------------------
    # Build physical network (grid)
    # -------------------------
    def _build_physical_network(self):
        G = nx.grid_2d_graph(self.grid_size, self.grid_size)
        G = nx.convert_node_labels_to_integers(G)
        # assign bandwidth on edges
        for u, v in G.edges():
            G[u][v]['bw'] = random.randint(PN_BW_LOW, PN_BW_HIGH)
        # assign cpu to nodes
        self.available_cpu = {n: random.randint(PN_CPU_LOW, PN_CPU_HIGH) for n in G.nodes()}
        self.G = G
        # precompute shortest path dictionary for efficiency
        self.all_pairs_paths = dict(nx.all_pairs_shortest_path(G))
        self.k_paths_cache.clear()
        self.PN_built = True

    # -------------------------
    # Sample a virtual network (grid)
    # -------------------------
    def _sample_virtual_network(self):
        vn = nx.grid_2d_graph(VN_SIZE, VN_SIZE)
        vn = nx.convert_node_labels_to_integers(vn)
        self.current_vn = vn
        # vn cpu demands
        self.vn_cpu = {v: random.randint(VN_CPU_LOW, VN_CPU_HIGH) for v in vn.nodes()}
        # vn bw demands for edges
        self.vn_bw = {}
        for u, v in vn.edges():
            self.vn_bw[(u, v)] = random.randint(VN_BW_LOW, VN_BW_HIGH)
        self.embedded_map = {}
        self.pointer = 0
        self.step_count = 0

    # -------------------------
    # Reset environment
    # -------------------------
    def reset(self, full=True):
        if full or not self.PN_built:
            self._build_physical_network()
        self._sample_virtual_network()
        return self._get_state()

    # -------------------------
    # Helper: convert node index to grid coords
    # -------------------------
    def _coord(self, node):
        return node // self.grid_size, node % self.grid_size

    # -------------------------
    # K-shortest paths helper (simple wrapper using shortest_simple_paths)
    # -------------------------
    def _k_shortest_paths(self, src, dst, k=K_PATHS):
        if dst in self.k_paths_cache[src]:
            return self.k_paths_cache[src][dst]
        paths = []
        try:
            gen = nx.shortest_simple_paths(self.G, src, dst)
            for p in islice(gen, k):
                paths.append(p)
        except Exception:
            # fallback to shortest_path if generator fails
            try:
                p = nx.shortest_path(self.G, src, dst)
                paths.append(p)
            except Exception:
                pass
        self.k_paths_cache[src][dst] = paths
        return paths

    # -------------------------
    # Feasibility check for embedding virtual node v at physical node p
    # It checks CPU and for links to already-embedded neighbors, tests k-shortest paths for BW feasibility
    # -------------------------
    def _feasible_embed(self, v, p):
        # CPU constraint
        if self.available_cpu[p] < self.vn_cpu[v]:
            return False
        # link constraints for neighbors already embedded
        for vn_nei in self.current_vn.neighbors(v):
            if vn_nei in self.embedded_map:
                pn_nei = self.embedded_map[vn_nei]
                required_bw = self.vn_bw.get((v, vn_nei), self.vn_bw.get((vn_nei, v), 0))
                # check candidate paths p -> pn_nei
                paths = self._k_shortest_paths(p, pn_nei, k=K_PATHS)
                ok = False
                for path in paths:
                    enough = True
                    for u, w in zip(path[:-1], path[1:]):
                        if self.G[u][w]['bw'] < required_bw:
                            enough = False
                            break
                    if enough:
                        ok = True
                        break
                if not ok:
                    return False
        return True

    # -------------------------
    # Apply embedding: consume CPU and BW along chosen path(s)
    # For simplicity, if multiple possible paths exist we pick the shortest feasible (first)
    # -------------------------
    def _apply_embedding(self, v, p):
        self.available_cpu[p] -= self.vn_cpu[v]
        # for neighbors already embedded
        for vn_nei in self.current_vn.neighbors(v):
            if vn_nei in self.embedded_map:
                pn_nei = self.embedded_map[vn_nei]
                required_bw = self.vn_bw.get((v, vn_nei), self.vn_bw.get((vn_nei, v), 0))
                # pick first feasible k-shortest path and consume bw
                paths = self._k_shortest_paths(p, pn_nei, k=K_PATHS)
                for path in paths:
                    enough = True
                    for u, w in zip(path[:-1], path[1:]):
                        if self.G[u][w]['bw'] < required_bw:
                            enough = False
                            break
                    if enough:
                        # consume
                        for u, w in zip(path[:-1], path[1:]):
                            self.G[u][w]['bw'] -= required_bw
                        break

    # -------------------------
    # State encoding: 3-channel image
    # Channel 0: pointer (1 at current physical pointer) + normalized CPU available on nodes
    # Channel 1: embedded_map mask (1 if node occupied) + VN current node demand overlay (we set VN demand at pointer if feasible)
    # Channel 2: feasible mask for the next VN node (1 if p is feasible), gives CNN the hint
    # -------------------------
    def _get_state(self):
        g = self.grid_size
        ch0 = np.zeros((g, g), dtype=np.float32)
        ch1 = np.zeros((g, g), dtype=np.float32)
        ch2 = np.zeros((g, g), dtype=np.float32)

        # normalized CPU map
        max_cpu = PN_CPU_HIGH if PN_CPU_HIGH > 0 else 1
        for node in self.G.nodes():
            r, c = self._coord(node)
            ch0[r, c] = float(self.available_cpu[node]) / float(max_cpu)

        # pointer marker (add 1.0 at pointer cell to give explicit signal)
        pr, pc = self._coord(self.pointer)
        ch0[pr, pc] = min(1.0, ch0[pr, pc] + 1.0)

        # embedded map on ch1 and VN-demand overlay
        for v, p in self.embedded_map.items():
            r, c = self._coord(p)
            ch1[r, c] = 1.0

        # feasible mask for next vn node across all pn nodes (ch2)
        remaining = [v for v in self.current_vn.nodes() if v not in self.embedded_map]
        next_v = remaining[0] if remaining else None
        if next_v is not None:
            # mark feasible pn slots on ch2
            for pn_node in self.G.nodes():
                if self._feasible_embed(next_v, pn_node):
                    r, c = self._coord(pn_node)
                    ch2[r, c] = 1.0

        # also overlay VN-node cpu demand at pointer cell on ch1 for hint (optional)
        if next_v is not None:
            demand = float(self.vn_cpu[next_v]) / float(VN_CPU_HIGH + 1e-6)
            ch1[pr, pc] = min(1.0, ch1[pr, pc] + demand)

        state = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
        return state

    # -------------------------
    # Step function: actions 0..7 move pointer, action 8 embed
    # Movement allowed if inside grid; embed tries to embed next unembedded VN node at pointer
    # Reward shaping:
    #  - +node_reward for each successful node embed (scaled by VN size)
    #  - +bonus for full VN completion
    #  - small negative per-step move penalty to encourage efficient moves
    #  - small penalty for failed embed attempts
    # -------------------------
    def step(self, action):
        self.step_count += 1
        reward = 0.0
        done = False
        g = self.grid_size

        # moves mapping (8-neighborhood)
        moves = {
            0: (-1, 0), 1: (1, 0),
            2: (0, 1),  3: (0, -1),
            4: (-1, 1), 5: (-1, -1),
            6: (1, 1),  7: (1, -1)
        }

        if action in range(0, 8):
            di, dj = moves[action]
            i, j = self._coord(self.pointer)
            ni, nj = i + di, j + dj
            if 0 <= ni < g and 0 <= nj < g:
                self.pointer = ni * g + nj
            reward -= 0.01  # small movement cost

        elif action == 8:
            # embedding attempt for next unembedded VN node
            remaining = [v for v in self.current_vn.nodes() if v not in self.embedded_map]
            if not remaining:
                # nothing to embed, small positive
                reward += 0.5
                done = True
            else:
                v = remaining[0]
                p = self.pointer
                if self._feasible_embed(v, p):
                    self._apply_embedding(v, p)
                    self.embedded_map[v] = p
                    # node reward scaled to VN size (bigger VN -> bigger node reward)
                    node_reward = 2.0 * (1.0 + (len(self.current_vn.nodes()) / 9.0))
                    reward += node_reward
                    # partial progress bonus
                    progress = len(self.embedded_map) / float(self.current_vn.number_of_nodes())
                    reward += 1.0 * progress
                    if len(self.embedded_map) == self.current_vn.number_of_nodes():
                        reward += 8.0  # completion bonus
                        done = True
                else:
                    reward -= 0.05  # failed attempt penalty
        else:
            reward -= 0.1

        if self.step_count >= MAX_STEPS_PER_VN:
            done = True

        return self._get_state(), float(reward), bool(done), {}
