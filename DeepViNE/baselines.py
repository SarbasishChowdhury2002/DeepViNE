# baselines.py – Heuristic baseline algorithms with bandwidth & path checks
# Replaces simplified CPU-only baselines with path/bandwidth-aware versions.
import random
import networkx as nx

def _can_allocate_path(G, path, required_bw):
    """Return True if all edges on path have >= required_bw."""
    for u, v in zip(path[:-1], path[1:]):
        if G[u][v]['bw'] < required_bw:
            return False
    return True

def _apply_path_bw_allocation(G, path, required_bw):
    """Deduct required_bw from each edge on the path."""
    for u, v in zip(path[:-1], path[1:]):
        G[u][v]['bw'] -= required_bw

def random_embedding(env):
    """
    Random embedding that respects CPU and bandwidth along shortest paths.
    Returns True if successful, False if blocked.
    """
    vn_nodes = list(env.current_vn.nodes())
    mapping = {}

    # local copies (we will modify env only on final commit)
    # but for simplicity, we will operate on env state directly (like run_train does)
    for v in vn_nodes:
        candidates = []
        for p in env.G.nodes():
            if env.available_cpu[p] < env.vn_cpu[v]:
                continue
            # check link feasibility to already embedded neighbors
            ok = True
            for vn_neighbor in env.current_vn.neighbors(v):
                if vn_neighbor in mapping:
                    p_neighbor = mapping[vn_neighbor]
                    try:
                        path = env.all_pairs_paths[p][p_neighbor]
                    except KeyError:
                        ok = False
                        break
                    required_bw = env.vn_bw.get((v, vn_neighbor), env.vn_bw.get((vn_neighbor, v), 0))
                    if not _can_allocate_path(env.G, path, required_bw):
                        ok = False
                        break
            if ok:
                candidates.append(p)
        if not candidates:
            return False
        p_chosen = random.choice(candidates)
        mapping[v] = p_chosen

    # commit allocations
    for v, p in mapping.items():
        env.available_cpu[p] -= env.vn_cpu[v]
        # allocate bw for neighbor links (bidirectional)
        for vn_neighbor in env.current_vn.neighbors(v):
            if vn_neighbor in mapping:
                p_neighbor = mapping[vn_neighbor]
                path = env.all_pairs_paths[p][p_neighbor]
                required_bw = env.vn_bw.get((v, vn_neighbor), env.vn_bw.get((vn_neighbor, v), 0))
                _apply_path_bw_allocation(env.G, path, required_bw)
    return True


def firstfit_embedding(env):
    """
    FirstFit embedding with path/bandwidth checking.
    Traverses physical nodes in order and assigns the first feasible.
    """
    vn_nodes = list(env.current_vn.nodes())
    mapping = {}

    for v in vn_nodes:
        assigned = False
        for p in env.G.nodes():
            if env.available_cpu[p] < env.vn_cpu[v]:
                continue
            ok = True
            for vn_neighbor in env.current_vn.neighbors(v):
                if vn_neighbor in mapping:
                    p_neighbor = mapping[vn_neighbor]
                    try:
                        path = env.all_pairs_paths[p][p_neighbor]
                    except KeyError:
                        ok = False
                        break
                    required_bw = env.vn_bw.get((v, vn_neighbor), env.vn_bw.get((vn_neighbor, v), 0))
                    if not _can_allocate_path(env.G, path, required_bw):
                        ok = False
                        break
            if ok:
                mapping[v] = p
                assigned = True
                break
        if not assigned:
            return False

    # commit
    for v, p in mapping.items():
        env.available_cpu[p] -= env.vn_cpu[v]
        for vn_neighbor in env.current_vn.neighbors(v):
            if vn_neighbor in mapping:
                p_neighbor = mapping[vn_neighbor]
                path = env.all_pairs_paths[p][p_neighbor]
                required_bw = env.vn_bw.get((v, vn_neighbor), env.vn_bw.get((vn_neighbor, v), 0))
                _apply_path_bw_allocation(env.G, path, required_bw)
    return True


def bestfit_embedding(env):
    """
    BestFit embedding (choose physical node with largest available CPU)
    while respecting path bandwidth.
    """
    vn_nodes = list(env.current_vn.nodes())
    mapping = {}

    for v in vn_nodes:
        candidates = [p for p in env.G.nodes() if env.available_cpu[p] >= env.vn_cpu[v]]
        feasible = []
        for p in candidates:
            ok = True
            for vn_neighbor in env.current_vn.neighbors(v):
                if vn_neighbor in mapping:
                    p_neighbor = mapping[vn_neighbor]
                    try:
                        path = env.all_pairs_paths[p][p_neighbor]
                    except KeyError:
                        ok = False
                        break
                    required_bw = env.vn_bw.get((v, vn_neighbor), env.vn_bw.get((vn_neighbor, v), 0))
                    if not _can_allocate_path(env.G, path, required_bw):
                        ok = False
                        break
            if ok:
                feasible.append(p)
        if not feasible:
            return False
        # choose candidate with maximum available CPU
        p_chosen = max(feasible, key=lambda x: env.available_cpu[x])
        mapping[v] = p_chosen

    # commit
    for v, p in mapping.items():
        env.available_cpu[p] -= env.vn_cpu[v]
        for vn_neighbor in env.current_vn.neighbors(v):
            if vn_neighbor in mapping:
                p_neighbor = mapping[vn_neighbor]
                path = env.all_pairs_paths[p][p_neighbor]
                required_bw = env.vn_bw.get((v, vn_neighbor), env.vn_bw.get((vn_neighbor, v), 0))
                _apply_path_bw_allocation(env.G, path, required_bw)
    return True
