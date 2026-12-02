"""Box-constrained weighted multiplicative-regularized CSI comparison."""

import numpy as np
from scipy.optimize import minimize

from irwri_pixel import differences, differences_adjoint


def power(x):
    return float(np.vdot(x, x).real)


class CurrentTrack:
    def __init__(self, port):
        self.port = port
        self.current = np.zeros_like(port.B)
        self.gradient = None
        self.direction = None
        self.active = port.upper > 0.
        rms_floor = .05 * port.upper.max()
        self.floor = rms_floor**2 * power(port.B)

    def update(self, material, first):
        port = self.port
        contrast = (port.z * material)[:, None]
        field = port.B + port.volume.apply(self.current)
        port_error = port.receive(self.current) - port.Y
        domain_error = self.current - contrast * field
        weight = 0.0 if first else 1.0 / max(power(contrast * port.B), self.floor, 1e-30)
        gradient = port.back(port_error) / port.scale
        if weight:
            gradient += weight * (domain_error - port.volume.adjoint(contrast.conj() * domain_error))
        gradient[~self.active] = 0.
        direction = -gradient
        if self.gradient is not None:
            beta = max(0., float(np.vdot(gradient, gradient - self.gradient).real)
                       / max(power(self.gradient), 1e-30))
            direction += beta * self.direction
        descent = float(np.vdot(direction, gradient).real)
        if descent >= 0.:
            direction = -gradient
            descent = -power(gradient)
        domain_dir = direction - contrast * port.volume.apply(direction)
        denominator = power(port.receive(direction)) / port.scale + weight * power(domain_dir)
        self.current += max(0., -descent / max(denominator, 1e-30)) * direction
        self.gradient, self.direction = gradient, direction
        self.field = port.z * (port.B + port.volume.apply(self.current))
        self.data_sse = power(port.receive(self.current) - port.Y) / port.scale
        self.domain_weight = 1. / max(power(contrast * port.B), self.floor, 1e-30)
        self.domain_sse = self.domain_weight * power(self.current - material[:, None] * self.field)


def mr_csi(ports, timer, monitor):
    """Eq. 42 and Eq. 50 of van den Berg-Abubakar with the shared real box."""
    material, shape = np.zeros_like(ports[0].upper), ports[0].shape
    upper = ports[0].upper
    tracks = [CurrentTrack(port) for port in ports]
    maximum = max(float(upper.max()), 1e-30)
    bounds = list(zip(np.zeros_like(upper), upper, strict=True))
    for step in range(1, 129):
        timer.check()
        for track in tracks:
            track.update(material, step == 1)
        base_dx, base_dy = differences(material / maximum, shape)
        epsilon = max(1e-6, float(np.mean([track.domain_sse for track in tracks])))
        lagged_weights = 1. / (base_dx**2 + base_dy**2 + epsilon)
        curvature = sum(track.domain_weight * np.sum(abs(track.field)**2, axis=1) for track in tracks)
        cross = sum(track.domain_weight * np.sum((track.current * track.field.conj()).real, axis=1)
                    for track in tracks)
        constant = sum(track.data_sse + track.domain_weight * power(track.current) for track in tracks)

        def objective(trial):
            timer.check()
            dx, dy = differences(trial / maximum, shape)
            tv_factor = float(np.mean(lagged_weights * (dx**2 + dy**2 + epsilon)))
            tv_gradient = (2.0 / (trial.size * maximum)
                           * differences_adjoint(lagged_weights * dx, lagged_weights * dy))
            csi = (constant + np.dot(trial, curvature * trial - 2.0 * cross)) / len(tracks)
            csi_gradient = (2.0 / len(tracks)) * (curvature * trial - cross)
            return csi * tv_factor, tv_factor * csi_gradient + csi * tv_gradient

        result = minimize(objective, material, method="L-BFGS-B", jac=True, bounds=bounds,
                          options=dict(maxiter=8, maxfun=30, ftol=1e-11, gtol=1e-9))
        if not np.all(np.isfinite(result.x)):
            raise ArithmeticError("MR-CSI returned nonfinite material")
        material = result.x
        monitor.last_raw = material.copy()
        timer.counts["inverse_updates"] += 1
        timer.counts["mr_csi_current_steps"] += len(tracks)
        timer.counts["mr_csi_material_evaluations"] += result.nfev
        if step == 1 or step % 4 == 0:
            monitor.audit(material, step, "mr_csi_original_vie")
    return "MR_CSI_step_cap"
