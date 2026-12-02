"""Graph search, dynamic programming, exact small tours, and local improvement."""

import heapq
from itertools import count
import numpy as np
from ._validation import array, integer


def dijkstra(graph, source):
    """Nonnegative weighted adjacency dictionaries; returns distances and parents."""
    nodes = set(graph)
    for edges in graph.values():
        nodes.update(edges)
        if any(not np.isfinite(w) or w < 0 for w in edges.values()):
            raise ValueError("Dijkstra requires finite nonnegative weights")
    if source not in nodes:
        raise ValueError("source not present")
    distance = dict.fromkeys(nodes, float("inf"))
    distance[source], parents = 0.0, {}
    tie = count()
    queue = [(0.0, next(tie), source)]
    while queue:
        cost, _, u = heapq.heappop(queue)
        if cost != distance[u]:
            continue
        for v, weight in graph.get(u, {}).items():
            if cost + weight < distance[v]:
                distance[v] = cost + weight
                parents[v] = u
                heapq.heappush(queue, (distance[v], next(tie), v))
    return distance, parents


def knapsack(weights, values, capacity):
    """Exact 0/1 integer-capacity knapsack, O(n*capacity) memory and time."""
    integer(capacity, "capacity", 0)
    weights, values = np.asarray(weights), array(values, 1)
    if (
        weights.ndim != 1
        or len(weights) != len(values)
        or not np.issubdtype(weights.dtype, np.integer)
        or np.any(weights <= 0)
    ):
        raise ValueError("positive integer weights must match values")
    n = len(weights)
    table = np.zeros((n + 1, capacity + 1))
    for i, (w, value) in enumerate(zip(weights, values), 1):
        table[i] = table[i - 1]
        if w <= capacity:
            table[i, w:] = np.maximum(table[i - 1, w:], table[i - 1, :-w] + value)
    selected, remaining = [], capacity
    for i in range(n, 0, -1):
        if table[i, remaining] > table[i - 1, remaining]:
            selected.append(i - 1)
            remaining -= int(weights[i - 1])
    return float(table[-1, capacity]), selected[::-1]


def _distances(D):
    D = array(D, 2, "distances")
    if D.shape[0] != D.shape[1] or len(D) < 2 or (D < 0).any():
        raise ValueError("need square nonnegative distances for at least two nodes")
    return D


def tour_length(D, route):
    D = _distances(D)
    route = np.asarray(route)
    if not np.issubdtype(route.dtype, np.integer) or sorted(route.tolist()) != list(range(len(D))):
        raise ValueError("route must be a permutation of all nodes")
    return float(D[route, np.roll(route, -1)].sum())


def held_karp(D):
    """Exact closed TSP tour rooted at 0; O(n^2*2^n), limited to 16 nodes."""
    D = _distances(D)
    n = len(D)
    if n > 16:
        raise ValueError("educational exact solver is limited to 16 nodes")
    costs, parents = {(1, 0): 0.0}, {}
    for mask in range(1, 1 << n, 2):
        for last in range(n):
            if (mask, last) not in costs:
                continue
            for nxt in range(1, n):
                if mask & (1 << nxt):
                    continue
                key = mask | (1 << nxt), nxt
                candidate = costs[(mask, last)] + D[last, nxt]
                if candidate < costs.get(key, np.inf):
                    costs[key], parents[key] = candidate, last
    mask = (1 << n) - 1
    last = min(range(1, n), key=lambda j: costs[(mask, j)] + D[j, 0])
    value = costs[(mask, last)] + D[last, 0]
    route = [last]
    while last != 0:
        prev = parents[(mask, last)]
        mask ^= 1 << last
        route.append(prev)
        last = prev
    return float(value), route[::-1]


def two_opt(D, route=None):
    """Strictly improving segment reversals; local optimality, not a global guarantee."""
    D = _distances(D)
    route = list(range(len(D))) if route is None else list(route)
    value = tour_length(D, route)
    history = [value]
    while True:
        best, best_value = route, value
        for i in range(1, len(route) - 1):
            for j in range(i + 1, len(route)):
                candidate = route[:i] + route[i : j + 1][::-1] + route[j + 1 :]
                cost = tour_length(D, candidate)
                if cost < best_value - 1e-12:
                    best, best_value = candidate, cost
        if best_value >= value - 1e-12:
            return value, route, np.array(history)
        route, value = best, best_value
        history.append(value)
