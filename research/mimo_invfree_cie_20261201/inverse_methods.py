"""Calibration and data terms sharing one exact-state CIE material engine."""

from collections import Counter

import numpy as np
from scipy.linalg import solve
from scipy.optimize import lsq_linear

from inverse_physics import CurrentOperator

ARMS = ("blind", "joint", "explicit", "oracle", "implicit", "implicit_gls", "raw_profile")
D_CENTER = complex(0, -0.075)
D_SCALE = complex(0.3, 0.04)


def d_coordinates(d):
    shifted = d - D_CENTER
    return np.r_[shifted.real / D_SCALE.real, shifted.imag / D_SCALE.imag]


def d_values(q):
    real, imag = np.split(q, 2)
    return D_CENTER + real * D_SCALE.real + 1j * imag * D_SCALE.imag


def bounded_d(d):
    return d_values(np.clip(d_coordinates(d), -1, 1))


def real_system(matrix, rhs):
    out = np.block([[matrix.real, -matrix.imag], [matrix.imag, matrix.real]])
    return out, np.r_[rhs.real, rhs.imag]


def squared_norm(array):
    return float(np.vdot(array, array).real)


def regularizer(chi, side, w_smooth, w_tv):
    if w_smooth == 0 and w_tv == 0:
        return 0.0, np.zeros_like(chi)
    image = chi.reshape(side, side)
    value = 0.0
    gradient = np.zeros_like(image)
    for axis in (0, 1):
        delta = np.diff(image, axis=axis)
        legs = np.sqrt(delta**2 + 0.01**2)
        value += 0.5 * w_smooth * np.mean(delta**2) + w_tv * np.mean(legs - 0.01)
        cotangent = (w_smooth * delta + w_tv * delta / legs) / delta.size
        if axis == 0:
            gradient[1:, :] += cotangent
            gradient[:-1, :] -= cotangent
        else:
            gradient[:, 1:] += cotangent
            gradient[:, :-1] -= cotangent
    return float(value), gradient.ravel()


class Fit:
    def __init__(self, public, arm, options, d_oracle=None):
        self.arm = arm
        self.options = options
        self.r = len(public["d_nominal"])
        self.eye = np.eye(self.r)
        self.numerical = Counter()
        self.coupling = np.asarray(public["rx_coupling"], float)
        self.launch = float(public["incident_amplitude"])
        self.sigma = float(public["raw_sigma"])
        self.port_gain = self.coupling[:, None] * self.coupling
        self.data = np.asarray(public["raw_obs"], complex)
        self.z = (self.data / self.launch - self.eye) / 1j
        self.goo = np.asarray(public["Goo"], complex)
        self.d_nominal = np.asarray(public["d_nominal"], complex)
        self.d_oracle = d_oracle
        self.profile_d = self.d_nominal.copy()
        self.profile_pg_max = 0.0
        self.profile_pg_last = None
        self.zii = self.z / self.port_gain
        self.explicit_inverse = None
        self.initial_condition = None
        if arm == "explicit":
            # Exactly the original nonlocal inverse-data transform. Denoising
            # or truncated SVD would change the named baseline.
            self.explicit_inverse = np.linalg.inv(self.zii)
            self.numerical["measured_K_inverse"] += 1
            self.initial_condition = float(np.linalg.cond(self.zii))
            k_rms_sv = np.linalg.norm(self.zii) / np.sqrt(self.r)
            typical_gain = np.sqrt(np.mean(self.port_gain**2))
            self.explicit_power_units = self.launch * typical_gain * k_rms_sv**2

        self.whitener = self.eye
        if arm == "implicit_gls":
            # Feasible GLS, anchored at the common zero-contrast initialization.
            # Mscaled_ref is independent of the material search; the subsequent
            # constrained d profile solves the frozen correlated linear fit.
            d_reference = self.column_d(self.goo)
            m_reference = (np.diag(d_reference) - self.goo) / self.port_gain
            self.whitener = solve(m_reference, self.eye, check_finite=False)
            self.numerical["reference_Ksolves"] += 1
            design = (self.z[:, :, None] * self.whitener[None, :, :]).transpose(0, 2, 1)
            design = design.reshape(-1, self.r)
            design = design / np.diag(self.port_gain)[None, :]
            self.gls_design, _ = real_system(design, np.zeros(self.r**2))
            self.gls_design[:, :self.r] *= D_SCALE.real
            self.gls_design[:, self.r:] *= D_SCALE.imag
            self.gls_offset = design @ np.full(self.r, D_CENTER)

        self.current = CurrentOperator(
            int(public["coarse_side"]), float(public["domain_width"]),
            float(public["wavenumber"]), public["port_positions"],
            rtol=float(options["current_rtol"]),
            max_fft_iterations=int(options["max_fft_iterations"]),
        )
        self.n = self.current.n

    def starting_point(self):
        initial_chi = np.full(self.n, self.options["chi_initial"], float)
        if self.arm == "joint":
            return np.r_[initial_chi, d_coordinates(self.d_nominal)]
        return initial_chi

    def bounds(self):
        bounds = [(0, self.options["chi_upper"])] * self.n
        if self.arm == "joint":
            bounds += [(-1, 1)] * (2 * self.r)
        return bounds

    def response(self, q, d):
        m = np.diag(d) - q
        k = solve(m, self.eye, check_finite=False)
        self.numerical["modeled_port_solves"] += 1
        return self.launch * (self.eye + 1j * self.port_gain * k), k

    def raw_gradient(self, b, k):
        residual = b - self.data
        g = -1j * self.launch * self.port_gain * residual
        kh = k.conj().T
        cotangent = kh @ g @ kh
        return 0.5 * squared_norm(residual), cotangent, -np.diag(cotangent)

    def column_d(self, q):
        rhs = self.eye + self.z @ (q / self.port_gain)
        numerator = np.sum(self.z.conj() * rhs, axis=0)
        denominator = np.sum(abs(self.z)**2, axis=0)
        scaled = np.divide(
            numerator, denominator,
            out=self.d_nominal.copy() / np.diag(self.port_gain),
            where=denominator > 0,
        )
        return bounded_d(scaled * np.diag(self.port_gain))

    def gls_d(self, q):
        rhs = (self.eye + self.z @ (q / self.port_gain)) @ self.whitener
        rhs = rhs.ravel() - self.gls_offset
        rhs = np.r_[rhs.real, rhs.imag]
        # BVLS uses an exact dense small linear design and checks its box KKT.
        sol = lsq_linear(self.gls_design, rhs, bounds=(-1, 1), method="bvls",
                         tol=1e-11)
        self.numerical["implicit_gls_BVLS_iterations"] += sol.nit
        if not sol.success:
            raise FloatingPointError(f"GLS d projection failed: {sol.message}")
        return d_values(sol.x)

    def implicit_value(self, q, d):
        matrix = (np.diag(d) - q) / self.port_gain
        residual = self.z @ matrix - self.eye
        right = residual @ self.whitener
        gain = self.launch
        value = 0.5 * gain**2 * squared_norm(right)
        cotangent = -gain**2 * (
            self.z.conj().T @ right @ self.whitener.conj().T
        ) / self.port_gain
        return value, cotangent

    def explicit_value(self, q):
        contradiction = self.explicit_inverse + q
        d = bounded_d(np.diag(contradiction))
        off = contradiction.copy()
        np.fill_diagonal(off, 0)
        gain = self.explicit_power_units
        return 0.5 * gain**2 * squared_norm(off), gain**2 * off, d

    def profile(self, q):
        # Warm starts come only from prior accepted public-data iterates.
        x = d_coordinates(self.profile_d)
        b, k = self.response(q, d_values(x))
        value, cotangent, gd = self.raw_gradient(b, k)
        pg = np.inf
        for sweep in range(self.options["profile_sweeps"]):
            self.numerical["raw_profile_sweeps"] += 1
            real_grad = np.r_[D_SCALE.real * gd.real, D_SCALE.imag * gd.imag]
            pg = np.max(abs(x - np.clip(x - real_grad, -1, 1)))
            if pg < self.options["profile_pgtol"]:
                break
            rank_one = np.einsum("ik,kj->ijk", k, k)
            complex_jac = (-1j * self.launch * self.port_gain[:, :, None]
                           * rank_one).reshape(-1, self.r)
            jac, rhs = real_system(complex_jac, (self.data - b).ravel())
            jac[:, :self.r] *= D_SCALE.real
            jac[:, self.r:] *= D_SCALE.imag
            damping = self.options["profile_damping"] * float(np.mean(np.sum(jac**2, axis=0)))
            damping_rows = np.sqrt(max(1e-14, damping)) * np.eye(2 * self.r)
            step = lsq_linear(np.vstack([jac, damping_rows]),
                              np.r_[rhs, np.zeros(2 * self.r)],
                              bounds=(-1 - x - 1e-15, 1 - x + 1e-15), method="bvls",
                              tol=1e-9)
            self.numerical["raw_profile_BVLS_iterations"] += step.nit
            if not step.success:
                self.numerical["raw_profile_failed_linear_steps"] += 1
                break
            for power in range(self.options["profile_line_search_steps"]):
                p = np.clip(x + (0.5**power) * step.x, -1, 1)
                bp, kp = self.response(q, d_values(p))
                trial, new_cotangent, new_gd = self.raw_gradient(bp, kp)
                self.numerical["raw_profile_trial_steps"] += 1
                if trial < value:
                    x, b, k, value = p, bp, kp, trial
                    cotangent, gd = new_cotangent, new_gd
                    break
            else:
                self.numerical["raw_profile_rejected_steps"] += 1
                break
        real_grad = np.r_[D_SCALE.real * gd.real, D_SCALE.imag * gd.imag]
        pg = float(np.max(abs(x - np.clip(x - real_grad, -1, 1))))
        self.profile_pg_last = pg
        self.profile_pg_max = max(self.profile_pg_max, pg)
        if pg >= self.options["profile_pgtol"]:
            self.numerical["raw_profile_incomplete_evaluations"] += 1
        return value, cotangent, d_values(x), b, k, pg

    def evaluate(self, v):
        chi = v[:self.n]
        h, total = self.current.state(chi)
        q = self.goo + h
        pg = None
        if self.arm == "raw_profile":
            value, cotangent, d, b, k, pg = self.profile(q)
        elif self.arm in ("blind", "joint", "oracle"):
            d = self.d_nominal
            if self.arm == "joint":
                d = d_values(v[self.n:])
            if self.arm == "oracle":
                d = self.d_oracle
            b, k = self.response(q, d)
            value, cotangent, gd = self.raw_gradient(b, k)
        else:
            if self.arm == "explicit":
                value, cotangent, d = self.explicit_value(q)
            else:
                d = self.gls_d(q) if self.arm == "implicit_gls" else self.column_d(q)
                value, cotangent = self.implicit_value(q, d)
            b, k = self.response(q, d)
        data_value = value
        prior, gradient_prior = regularizer(
            chi, self.current.side, self.options["prior_smooth"], self.options["prior_tv"])
        grad_x = self.current.pullback(total, cotangent) + gradient_prior
        gradient = grad_x
        if self.arm == "joint":
            gradient = np.r_[grad_x, gd.real * D_SCALE.real, gd.imag * D_SCALE.imag]

        matrix = np.diag(d) - q
        raw_loss = 0.5 * squared_norm(b - self.data)
        port_equilibrium = float(np.linalg.norm(matrix @ k - self.eye) / np.sqrt(self.r))
        reciprocity = float(np.linalg.norm(k - k.T) / max(np.linalg.norm(k), 1e-300))
        if not np.isfinite(value + prior) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Nonfinite objective or material gradient")
        if port_equilibrium > 1e-8 or reciprocity > 1e-6:
            raise FloatingPointError(f"Port equilibrium/reciprocity {port_equilibrium:g}/{reciprocity:g}")

        audit = dict(
            objective=float(value + prior), data_objective=float(data_value), prior=prior,
            raw_loss=raw_loss, raw_score=raw_loss + prior,
            raw_relative_fit=float(np.linalg.norm(b - self.data) / np.linalg.norm(self.data)),
            reduced_noise_energy=float(2 * raw_loss / (self.r**2 * self.sigma**2)),
            current_residual=self.current.last_residual, port_equilibrium=port_equilibrium,
            reciprocity=reciprocity, profile_projected_gradient=pg,
        )
        return float(value + prior), gradient, audit, d.copy(), b, k, h
