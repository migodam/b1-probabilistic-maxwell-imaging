"""Theory checks using only analytical examples and the published OED development tangent.

From the repository root, run this file with the existing OED NumPy/SciPy environment.
It reads no blind observation, field, prediction or score.
"""

import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd
from scipy.optimize import newton


HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "research/interface_oed_20261207/oed.py").is_file())
OLD = ROOT / "research/interface_oed_20261207"
sys.path.insert(0, str(OLD))
import oed


def spectral_ratio(fit, target):
    """Give the norm of the prediction operator on the image of the fit map."""
    _, singular, right = svd(fit, full_matrices=False)
    if len(singular) != fit.shape[1] or singular[-1] <= singular[0] * 1.e-12:
        raise ValueError("This witness requires column injectivity in the restricted chart.")
    inverse_axes = right.T / singular
    gain = np.linalg.norm(target @ inverse_axes, ord=2)
    return float(gain), inverse_axes, singular


def fit_for(archive, blocks):
    base = oed.WITH_REPEAT if oed.REPEAT in blocks else oed.OLD
    factors = [archive["five_anchors__" + base]]
    factors.extend(archive["five_anchors__" + name] for name in blocks if name != oed.REPEAT)
    return np.vstack(factors)


def exposed_transfer():
    """Choose by published angle only. Then evaluate the separate published frequency."""
    names = tuple(oed.ANGLES) + tuple(oed.FREQUENCIES) + (oed.REPEAT,)
    subsets = [s for size in range(len(names) + 1) for s in itertools.combinations(names, size)]
    results = []
    for grid in (7, 16):
        archive = oed.read_npz(OLD / f"oed_grid{grid}_tangents.npz")
        charts = oed.physical_subspaces(archive)
        for name, tangent in charts.items():
            design = archive["held_port"] @ tangent
            choices = []
            for blocks in subsets:
                fit = fit_for(archive, blocks) @ tangent
                gain, _, _ = spectral_ratio(fit, design)
                choices.append((blocks, gain))
            good = [choice for choice in choices if choice[1] <= 2.]
            if good:
                chosen, gamma_d = min(good, key=lambda x: (len(x[0]), x[1], x[0]))
            else:
                chosen, gamma_d = min(choices, key=lambda x: (x[1], len(x[0]), x[0]))
            fit = fit_for(archive, chosen) @ tangent
            target = archive["held_freq"] @ tangent
            gamma_h, inverse_axes, sig = spectral_ratio(fit, target)
            des_w = design @ inverse_axes
            tgt_w = target @ inverse_axes
            deficit = tgt_w.T @ tgt_w - des_w.T @ des_w
            one_sided = max(0., float(np.linalg.eigvalsh(deficit)[-1]))
            bound = np.sqrt(gamma_d**2 + one_sided)
            assert gamma_h <= bound + 1e-11
            results.append(dict(grid=grid, chart=name, dimension=tangent.shape[1], blocks=chosen,
                                design_feasible=bool(good), total_vector_gamma_design=gamma_d,
                                total_vector_gamma_frequency=gamma_h, gram_transfer_gap=one_sided,
                                transfer_bound=float(bound), fit_smin=float(sig[-1]),
                                fit_smax=float(sig[0]), scans_added=22 * len(chosen)))
    return results


def deb(omega, e_inf, amplitude, tau, cond):
    return e_inf + amplitude / (1 - 1j * omega * tau) + 1j * cond / omega


def drude(omega, e_inf, strength, damping, cond):
    return e_inf - strength / (omega * (omega + 1j * damping)) + 1j * cond / omega


def two_frequency(kind, omega, measured):
    """Closed-form inverse, including an unknown independent DC conductivity."""
    re, im = measured.real, measured.imag
    re_diff = re[0] - re[1]
    current_diff = omega[0] * im[0] - omega[1] * im[1]
    if kind == "debye":
        rate = -re_diff / current_diff
        b = 1. / (1. + (omega * rate)**2)
        amplitude = re_diff / (b[0] - b[1])
        e_inf = re[0] - amplitude * b[0]
        cond = omega[0] * (im[0] - amplitude * omega[0] * rate * b[0])
    else:
        rate = -current_diff / re_diff
        b = 1. / (omega**2 + rate**2)
        amplitude = -re_diff / (b[0] - b[1])
        e_inf = re[0] + amplitude * b[0]
        cond = omega[0] * im[0] - amplitude * rate * b[0]
    return np.array([e_inf, amplitude, rate, cond])


def dielectric_jacobian(kind, omega, p):
    _, amplitude, rate, _ = p
    if kind == "debye":
        rel = 1 - 1j * omega * rate
        complex_columns = [np.ones(len(omega)), 1/rel, 1j*omega*amplitude/rel**2, 1j/omega]
    else:
        den = omega * (omega + 1j * rate)
        complex_columns = [np.ones(len(omega)), -1/den, 1j*omega*amplitude/den**2, 1j/omega]
    matrix = np.column_stack(complex_columns)
    return np.vstack((matrix.real, matrix.imag))


def dispersion_example():
    output = {}
    for name, wave, first, second in (
            ("debye", deb, (2., 4., 1., 0.), (3., 5., 2., 0.)),
            ("drude", drude, (6., 4., 1., 0.), (5., 5., 2., 0.))):
        pair = wave(1., *first), wave(1., *second)
        assert abs(pair[0]-pair[1]) == 0.
        test = np.array([3.1, 2.3, 0.7, 0.19])
        omega = np.array([0.82, 1.39])
        measured = wave(omega, *test)
        recovered = two_frequency(name, omega, measured)
        assert np.max(np.abs(test-recovered)) < 1e-12
        separated = np.linalg.svd(dielectric_jacobian(name, omega, test), compute_uv=False)
        close = np.linalg.svd(dielectric_jacobian(name, np.array([1., 1.001]), test), compute_uv=False)
        output[name] = dict(common_at_1=[pair[0].real, pair[0].imag],
                            difference_at_2=float(abs(wave(2., *first)-wave(2., *second))),
                            two_frequency_reconstruction_error=float(np.max(np.abs(test-recovered))),
                            separated_frequencies=omega.tolist(), normalized_unit_smin=float(separated[-1]),
                            nearly_repeated_smin=float(close[-1]))
    return output


def bulk_stencil():
    """Periodic homogeneous space-dispersion check for staggered stencils, in e^{-i wt}."""
    output = []
    for order in (2, 4):
        for eps in (8.6 + .26j, 12. + .26j):
            k = 2*np.pi*np.sqrt(eps)
            for label, ray in (("axis", (1., 0., 0.)), ("space_diagonal", (1., 1., 1.))):
                direction = np.array(ray) / np.linalg.norm(ray)
                for n in (16, 24, 32, 64, 128):
                    reference = k * .8 / n

                    def residual(x):
                        component = x * direction
                        symbol = 2*np.sin(component/2)
                        if order == 4:
                            symbol = 2 * (9/8*np.sin(component/2) - 1/24*np.sin(3*component/2))
                        return symbol @ symbol - reference**2

                    qh = complex(newton(residual, reference, tol=2.e-15, maxiter=30))
                    rel = qh / reference - 1
                    leading = (np.sum(direction**4)/24 if order == 2 else 3*np.sum(direction**6)/640)
                    output.append(dict(order=order, epsilon_real=eps.real, ray=label, n=n,
                                       relative_complex_wavenumber=[rel.real, rel.imag],
                                       relative_phase_error=float(qh.real/reference.real - 1),
                                       relative_attenuation_error=float(qh.imag/reference.imag - 1),
                                       absolute_root_residual=float(abs(residual(qh))),
                                       finite_leading_coefficient=float((rel/reference**order).real),
                                       limiting_coefficient=float(leading)))
    return output


def failure_constructions():
    eps = .01
    f = np.array([[1., 1.], [0., eps]])
    h = np.array([[1., -1.]])
    whole, _, _ = spectral_ratio(f, h)
    col = [float(abs(h[0, i]) / np.linalg.norm(f[:, i])) for i in range(2)]
    assert np.isclose(whole, np.sqrt(1. + 4./eps**2))
    # Squared loss Shapley shares of cancelling complex errors in one real channel.
    baseline = 1.
    removed = [2., -1.5, .4]
    names = "DNT"
    shares = np.zeros(3)
    for order in itertools.permutations(range(3)):
        error = baseline
        for index in order:
            next_error = error - removed[index]
            shares[index] += (error**2 - next_error**2) / 6
            error = next_error
    remainder = (baseline - sum(removed))**2
    assert abs(sum(shares) + remainder - 1) < 1.e-13
    poles = np.arange(1.,5.)
    residues = np.array([5/3,-20,65,-170/3])
    omega = np.array([1.,2.,3.])
    material = []
    for sign in (-1,1):
        weights = 1 + sign*.01*residues
        assert np.min(weights) > 0
        material.append(2+sign*.01 + (1/(poles[None,:]-1j*omega[:,None])) @ weights)
    distinct = abs(material[0]-material[1])
    assert max(distinct[:2]) < 2.e-15 and distinct[-1] > .003
    return dict(separate_gains=col, joint_gain=whole, cancelling_error_shapley_pct={
        **{tag: float(100*x) for tag, x in zip(names, shares)}, "remaining":100*remainder},
        four_pole_passive_pair=dict(frequencies=omega.tolist(),abs_difference=distinct.tolist(),
                                    min_residue=float(np.min(1-.01*abs(residues)))))


if __name__ == "__main__":
    result = dict(exposed_transfer=exposed_transfer(), dispersion=dispersion_example(),
                  bulk_stencil=bulk_stencil(), algebra=failure_constructions())
    (HERE / "astra_witness.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
