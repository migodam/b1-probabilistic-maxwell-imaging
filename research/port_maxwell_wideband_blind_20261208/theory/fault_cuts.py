"""Exact fixed-width cut after up to f open bridges, with independent small-graph checks."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter
import json

import networkx as nx
import numpy as np


def periodic_graph(m, q, layout):
    """Site-local pairs and (i -> i+1 mod m) port pairs."""
    if m < 3 or q not in (2, 3):
        raise ValueError("Use at least three sites and two or three polarizations.")
    rails = [(p, p) for p in range(q)]
    path = [(p, p + 1) for p in range(q - 1)]
    if layout == 'planar_full_local' and q == 3:
        n = m*q
        if m % 2 == 0:
            return [(i, (i+step) % n) for i in range(n) for step in (1, 2)]
        # Each tuple gives the left/right stubs in outer-to-inner order within the annular tile.
        tiles = [('AAZZ','AMMZ')] + [('AAZZ','MM'),('AZ','AMMZ')] * ((m-1)//2)
        number = {'A':0,'M':1,'Z':2}
        edges = []
        for i, (_, right) in enumerate(tiles):
            nxt = (i+1) % m
            pairs = path if i == 0 else combinations(range(q), 2)
            edges.extend((i*q+a,i*q+b) for a,b in pairs)
            edges.extend((i*q+number[a],nxt*q+number[b]) for a,b in zip(right,tiles[nxt][0],strict=True))
        return edges
    if layout == 'path_diagonal':
        local, inter = path, rails + [(q - 1, 0)]
    elif layout == 'planar_path' and q == 3:
        local, inter = path, [(0,0),(2,2),(1,0),(2,1)]
    elif layout == 'triangle' and q == 3:
        local, inter = list(combinations(range(q), 2)), rails
    elif layout == 'ordinary_ladder' and q == 2:
        local, inter = path, rails
    else:
        raise ValueError((layout, q))
    edges = []
    for station in range(m):
        edges.extend((station * q + a, station * q + b) for a, b in local)
        nxt = (station + 1) % m
        edges.extend((station * q + a, nxt * q + b) for a, b in inter)
    return edges


def robust_dp(m, q, edges, costs, faults):
    """Cost is already squared/summed. All allocations mean 'up to this many failures'."""
    states = 1 << q
    local = [[] for _ in range(m)]
    inter = [[] for _ in range(m)]
    for (i, j), c in zip(edges, costs, strict=True):
        a, u = divmod(i, q)
        b, v = divmod(j, q)
        if a == b:
            local[a].append((u, v, c))
        elif (a + 1) % m == b:
            inter[a].append((u, v, c))
        elif (b + 1) % m == a:
            inter[b].append((v, u, c))
        else:
            raise ValueError('Edges must be local or between neighboring cyclic stations.')

    def crossing(pairs, left, right):
        return [c for u, v, c in pairs if ((left >> u) ^ (right >> v)) & 1]

    def trimmed(values):
        values.sort(reverse=True)
        return [sum(values[j:]) for j in range(faults + 1)]

    @lru_cache(maxsize=None)
    def step(station, left, right):
        values = crossing(inter[station - 1], left, right)
        values += crossing(local[station], right, right)
        return trimmed(values)

    best = np.inf
    for first in range(0, states, 2):  # Fix port 0 to side 0.
        initial = trimmed(crossing(local[0], first, first))
        table = {(first, bool(first), j): cost for j, cost in enumerate(initial)}
        for station in range(1, m):
            next_table = {}
            for (left, seen_one, used), old in table.items():
                for right in range(states):
                    segment = step(station, left, right)
                    for extra in range(faults + 1 - used):
                        key = (right, seen_one or bool(right), used + extra)
                        trial = old + segment[extra]
                        if trial < next_table.get(key, np.inf):
                            next_table[key] = trial
            table = next_table
        for (last, seen_one, used), old in table.items():
            if seen_one:
                closure = trimmed(crossing(inter[-1], last, first))
                best = min(best, old + closure[faults - used])
    return float(best)


def exhaustive(edges, costs, n, faults):
    best = np.inf
    for cut in range(2, 1 << n, 2):
        crossing = sorted((c for (i, j), c in zip(edges, costs, strict=True)
                           if ((cut >> i) ^ (cut >> j)) & 1), reverse=True)
        best = min(best, sum(crossing[faults:]))
    return float(best)


def exhaustive_conditions(edges, costs, n, faults):
    # Independent check, explicitly deleting each physical fault set before minimizing.
    matrix = np.array([[bool(((cut >> i) ^ (cut >> j)) & 1) for i, j in edges]
                       for cut in range(2, 1 << n, 2)], dtype=float)
    worst = np.inf
    for failed in combinations(range(len(edges)), faults):
        active = np.array(costs, dtype=float)
        active[list(failed)] = 0
        worst = min(worst, (matrix @ active).min())
    return float(worst)


def run():
    rng = np.random.default_rng(812)
    records = []
    max_uniform = max_trimmed = max_fault = 0.
    for m in (3, 4, 5):
        for q, layout in ((2, 'path_diagonal'), (3, 'triangle'), (3, 'path_diagonal'),
                          (3,'planar_path'), (3,'planar_full_local')):
            edges = periodic_graph(m, q, layout)
            long_count = sum(i // q != j // q for i, j in edges)
            expected = (4 if q == 3 and layout in ('path_diagonal','planar_path') else 3) * m
            expected += int(layout == 'planar_full_local' and m % 2 == 1)
            assert long_count == expected
            graph = nx.Graph(edges)
            planar = nx.check_planarity(graph)[0]
            assert graph.number_of_edges() == len(edges) and min(d for _,d in graph.degree()) == 4
            if layout.startswith('planar_') or q == 2:
                assert planar
            random_cost = (rng.uniform(.03, .35, (6, len(edges)))**2).sum(axis=0)
            for faults in (0, 1, 2):
                uniform = robust_dp(m, q, edges, np.ones(len(edges)), faults)
                max_uniform = max(max_uniform, abs(uniform - (4 - faults)))
                dp = robust_dp(m, q, edges, random_cost, faults)
                brute = exhaustive(edges, random_cost, m * q, faults)
                max_trimmed = max(max_trimmed, abs(dp - brute))
                if m == 3:
                    direct = exhaustive_conditions(edges, random_cost, m * q, faults)
                    max_fault = max(max_fault, abs(dp - direct))
                records.append(dict(m=m, q=q, layout=layout, planar=bool(planar), long_count=long_count, faults=faults,
                                    uniform=uniform, dispersed_dp=dp, enumerated=brute))
    q, m = 2, 7
    edges = periodic_graph(m, q, 'ordinary_ladder')
    # Cut both rings at one seam; take the open rails and the two endpoint rungs as a Hamilton cycle.
    strong = [((i // q != j // q and abs(i // q - j // q) == 1)
               or (i // q == j // q and i // q in (0, m-1))) for i, j in edges]
    single = []
    for ell in (.18, 1/3, .42, .47, .49, .5, .8):
        h = min(ell, .5)
        if ell < 1/3:
            h, a = ell, ell
        elif 2/9 >= h**2 + (1 - 2*h)**2:
            h, a = 1/3, 1/3
        elif h == .5:
            a = 1e-6
            h = (1-a)/2
        else:
            a = 1 - 2*h
        cost = np.where(strong, h*h, a*a)
        measured = robust_dp(m, q, edges, cost, 1)
        assert abs(measured - (h*h+a*a)) < 1e-12
        single.append(dict(ell_over_b=ell, cycle=h, matching=a, after_one=measured))
    m = 120
    edges = periodic_graph(m, 3, 'triangle')
    start = perf_counter()
    long_cut = robust_dp(m, 3, edges, np.ones(len(edges)), 2)
    elapsed = perf_counter() - start
    square_plans = []
    for sites in range(3,10):
        n = sites*3
        square = nx.Graph((i,(i+step)%n) for i in range(n) for step in (1,2))
        is_planar = bool(nx.check_planarity(square)[0])
        assert is_planar == (sites % 2 == 0)
        square_plans.append(dict(sites=sites, electrical_ports=n, square_cycle_planar=is_planar))
    assert max(max_uniform, max_trimmed, max_fault) < 1e-11 and long_cut == 2
    return dict(rows=records, max_uniform_formula_error=max_uniform, max_dp_vs_cut_error=max_trimmed,
                max_dp_vs_explicit_fault_sets_error=max_fault, single_fault_examples=single,
                minimum_long_simple_triangle_candidate=square_plans,
                long_run=dict(sites=m, electrical_ports=m*3, edges=len(edges), after_two=long_cut,
                              wall_seconds=elapsed))


if __name__ == '__main__':
    destination = Path(__file__).with_name('fault_evidence.json')
    destination.write_text(json.dumps(run(), indent=2) + '\n')
