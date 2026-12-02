"""Map disjoint frozen port views to a masked, physically indexed phase graph."""
from dataclasses import dataclass
import sys

import numpy as np

from inputs import HERE

sys.path.insert(0, str(HERE.parent))
from phaseflow_metric import EdgeSet, PhaseFlowMetric, build_edges, consecutive_links


@dataclass
class PortGrid:
    shape: tuple
    mask: np.ndarray
    values: np.ndarray
    reference: np.ndarray
    selections: list
    edges: EdgeSet
    scales: np.ndarray

    def pack(self, port_values):
        result = np.zeros(self.shape, dtype=np.complex128)
        for i, (sel, value) in enumerate(zip(self.selections, port_values, strict=True)):
            result[i][sel] = value
        return result

    def unpack_cotangent(self, values):
        return [(values[i] / self.scales[i])[sel] for i, sel in enumerate(self.selections)]


def build_grid(case, bands):
    tx_ids = np.unique(np.concatenate([arrays["source_ids"] for arrays, *_ in bands]))
    rx_ids = np.unique(np.concatenate([arrays["receiver_ids"] for arrays, *_ in bands]))
    shape = (len(bands), len(rx_ids), len(tx_ids))
    graph_mask = np.zeros(shape, dtype=bool)
    observed = np.zeros(shape, dtype=np.complex128)
    empty = np.zeros_like(observed)
    scales = np.ones((shape[0],1,shape[2]))
    angular, selections = [], []
    for i, (arrays, reference, all_tx, all_rx) in enumerate(bands):
        tx, rx = arrays["source_ids"], arrays["receiver_ids"]
        src = np.searchsorted(tx_ids, tx)
        rec = np.searchsorted(rx_ids, rx)
        sel = np.ix_(rec, src)
        selections.append(sel)
        keep = arrays["mask"]
        graph_mask[i][sel] = keep
        observed[i][sel] = arrays["Y"]
        empty[i][sel] = np.where(keep, reference, 0)
        total = arrays["Y"] + reference
        scales[i,0,src] = [np.median(abs(total[keep[:,j],j])) for j in range(len(src))]
        ang = build_edges(graph_mask[i:i+1], receiver_ids=rx_ids, source_ids=tx_ids,
                          receiver_links=consecutive_links(all_rx, periodic=True), frequency_links=[])
        angular.append(ang.angular + i * shape[1] * shape[2])
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Training total-field scale must be finite and strictly positive")

    # The explicitly selected frozen band sequence defines frequency
    # neighbors. Pair only channels with the same physical Tx and Rx.
    frequency_links = list(zip(range(len(bands)-1),range(1,len(bands))))
    for f, g in frequency_links:
        one, two = bands[f][0], bands[g][0]
        for ids, coords in (("source_ids", "tx_geometry"), ("receiver_ids", "rx_geometry")):
            _, a, b = np.intersect1d(one[ids], two[ids], return_indices=True)
            np.testing.assert_allclose(one[coords][a], two[coords][b], atol=1e-12, rtol=0)
    freq = build_edges(graph_mask, receiver_ids=rx_ids, source_ids=tx_ids,
                       frequency_links=frequency_links)
    edges = EdgeSet(np.concatenate(angular), freq.frequency)
    return PortGrid(shape, graph_mask, observed, empty, selections, edges, scales)


class DirectRytov:
    """Direct complex log-ratio with optional receiver-axis phase lifting."""

    def __init__(self, observed, mask, reference, edges, *, unwrap):
        self.shape = observed.shape
        self.good = np.flatnonzero(mask)
        self.reference = reference.ravel()[self.good]
        index = np.full(mask.size, -1, dtype=np.intp)
        index[self.good] = np.arange(len(self.good))
        adjacency = [[] for _ in self.good]
        if unwrap:
            # A separate phase path for every retained source and frequency.
            # Same-source angular edges are receiver neighbors only.
            rx_neighbors = edges.angular[:,0] % self.shape[2] == edges.angular[:,1] % self.shape[2]
            for a, b in index[edges.angular[rx_neighbors]]:
                adjacency[a].append(b)
                adjacency[b].append(a)
        seen = np.zeros(len(self.good), dtype=bool)
        self.forest = []
        for root in range(len(self.good)):
            if seen[root]:
                continue
            order = [root]
            seen[root] = True
            for parent in order:
                for child in adjacency[parent]:
                    if not seen[child]:
                        self.forest.append((parent, child))
                        order.append(child)
                        seen[child] = True
        self.observed = self.features(observed.ravel()[self.good])
        if self.observed is None:
            raise ValueError("Direct log observed channel reaches the 1e-12 floor")

    def features(self, total):
        ratio = total / self.reference
        if np.any(abs(ratio) <= 1e-12):
            return None
        principal = np.angle(ratio)
        phase = principal.copy()
        for parent, child in self.forest:
            jump = principal[child] - principal[parent]
            jump -= 2 * np.pi * np.rint(jump / (2 * np.pi))
            phase[child] = phase[parent] + jump
        return np.log(abs(ratio)) + 1j * phase

    def loss_gradient(self, prediction):
        total = prediction.ravel()[self.good]
        values = self.features(total)
        gradient = np.zeros(self.shape, dtype=complex)
        if values is None:
            return np.inf, gradient
        residual = values - self.observed
        gradient.ravel()[self.good] = residual / total.conj() / len(self.good)
        return float(.5*np.mean(abs(residual)**2)), gradient


class Transform:
    def __init__(self, grid, kind):
        self.grid = grid
        reference = grid.reference / grid.scales
        total = (grid.values + grid.reference) / grid.scales
        if kind == "phase_flow":
            self.metric = PhaseFlowMetric(total, grid.mask, grid.edges, .05, envelope_weight=.08)
        else:
            self.metric = DirectRytov(total, grid.mask, reference, grid.edges,
                                      unwrap=kind == "rytov_unwrapped")

    def prediction(self, port_values):
        return (self.grid.pack(port_values) + self.grid.reference) / self.grid.scales

    def unpack(self, cotangent):
        return self.grid.unpack_cotangent(cotangent)
