"""Replay Cayley DR and native DR in exactly corresponding product metrics."""
import numpy as np
from scipy import linalg

from analytic import cylinder, slab
from experiment import FOLDER, write_json
from methods import WaveProjection, adjoint


class NativeProjection:
    """Work with (E,gamma*J) under the Euclidean product metric."""
    def __init__(self, op, data, gamma):
        self.op, self.data, self.gamma = op, data, gamma
        self.lu, self.read_basis = [], []
        for block, receiver in enumerate(op.R):
            _, singular, vh = np.linalg.svd(receiver, full_matrices=False)
            rank = np.count_nonzero(singular > 1e-12 * singular[0])
            orthonormal = vh[:rank]
            right = np.linalg.lstsq(orthonormal.T, receiver.T, rcond=None)[0].T
            fixed = np.linalg.lstsq(right, data[block], rcond=None)[0]
            gram = adjoint(op.G[block]) @ op.G[block] + gamma**2 * op.identity[0]
            system = np.block([[gram, orthonormal.conj().T],
                               [orthonormal, np.zeros((rank, rank))]])
            self.lu.append(linalg.lu_factor(system))
            self.read_basis.append((rank, fixed))

    def lift(self, current):
        return self.op.inc + self.op.G @ current, self.gamma * current

    def physical(self, total, weighted_current):
        rhs = adjoint(self.op.G) @ (total - self.op.inc) + self.gamma * weighted_current
        currents = np.array([linalg.lu_solve(factor, np.concatenate((r, fixed)))[:-rank]
                             for factor, r, (rank, fixed) in zip(self.lu, rhs, self.read_basis)])
        return self.lift(currents)

    def material(self, total, weighted_current, previous):
        # A common real slope picks the best rank-1 direction [1, gamma*q].
        def energy(block):
            return self.op.material_sum((abs(block)**2).sum(axis=-1))
        aa, cc = energy(total), energy(weighted_current)
        bb = self.op.material_sum((total.conj() * weighted_current).real.sum(axis=-1))
        maximum = np.arctan(self.gamma * self.op.upper)
        angle = .5 * np.arctan2(2 * bb, aa - cc)
        high = (
            aa * np.cos(maximum)**2 + 2 * bb * np.cos(maximum) * np.sin(maximum)
            + cc * np.sin(maximum)**2
        )
        boundary = np.where(high > aa, maximum, 0.)
        selected = np.where((angle >= 0.) & (angle <= maximum), angle, boundary)
        point = np.where(np.hypot(2 * bb, aa - cc) > 1e-30,
                         np.tan(selected) / self.gamma, previous)
        slope = self.gamma * self.op.contrast(point)
        field = (total + slope * weighted_current) / (1 + slope**2)
        return (field, slope * field), point


def run_replay(case):
    gamma, steps = .5, 200
    data = case.reference(case.truth)
    native = NativeProjection(case.op, data, gamma)
    cayley = WaveProjection(case.op, data, gamma)
    seeds = [case.truth + [.09, -.12]]
    direction = np.array([[0., 0.], [.25, .75], [.50, .50], [.75, .25], [1., 1.]])
    seeds += [case.op.upper * r for r in direction]
    rows = []
    for seed in seeds:
        _, j = case.op.forward(seed)
        e, z = native.lift(j)
        wm, wp = cayley.lift(j)
        q1, q2 = seed.copy(), seed.copy()
        max_point, max_state, max_projected, same_input = 0., 0., 0., 0.
        check = {}
        for step in range(1, steps + 1):
            an, bn = native.physical(e, z)
            aw, bw = cayley.physical(wm, wp)
            shared_e, shared_z = (wm + wp) / 2, (wm - wp) / (2j)
            same_an, same_bn = native.physical(shared_e, shared_z)
            (cn, dn), q1 = native.material(2 * an - e, 2 * bn - z, q1)
            reflected_e = (2 * aw - wm + 2 * bw - wp) / 2
            reflected_z = (2 * aw - wm - 2 * bw + wp) / (2j)
            (same_cn, same_dn), same_q = native.material(reflected_e, reflected_z, q2)
            (cw, dw), q2 = cayley.material(2 * aw - wm, 2 * bw - wp, q2)
            same_input = max(same_input, float(np.linalg.norm(same_an + 1j * same_bn - aw)),
                             float(np.linalg.norm(same_cn + 1j * same_dn - cw)),
                             float(np.linalg.norm(same_q - q2)))
            e, z = e + cn - an, z + dn - bn
            wm, wp = wm + cw - aw, wp + dw - bw
            max_point = max(max_point, float(np.linalg.norm(q1 - q2)))
            max_state = max(max_state, float(np.linalg.norm(e + 1j * z - wm)),
                            float(np.linalg.norm(e - 1j * z - wp)))
            max_projected = max(max_projected, float(np.linalg.norm(an + 1j * bn - aw)),
                                float(np.linalg.norm(cn + 1j * dn - cw)))
            if step in (1, 10, 50, 100, 200):
                check[str(step)] = float(np.linalg.norm(q1 - q2))
        rows.append(dict(seed=seed.tolist(), maximum_coordinate_defect=max_point,
                         same_input_projector_defect=same_input,
                         coordinate_defect_checkpoints=check,
                         maximum_iterate_defect=max_state,
                         maximum_projector_defect=max_projected,
                         terminal_native=q1.tolist(), terminal_cayley=q2.tolist()))
    return dict(steps=steps, gamma=gamma, equation="w_minus=E+i gamma J; w_plus=E-i gamma J",
                seed_replays=rows)


if __name__ == "__main__":
    for name, make in (("slab", slab), ("cylinder", cylinder)):
        write_json(FOLDER / name / "native_equivalence.json", run_replay(make()))
