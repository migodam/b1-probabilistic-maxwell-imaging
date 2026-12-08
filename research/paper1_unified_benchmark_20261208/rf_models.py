"""Passive RF front ends and receiver schedules for the matched experiment."""

from dataclasses import dataclass
import importlib.util
import sys
from time import perf_counter

import numpy as np

from rf_observation import Chart, ROOT, SIGMA, sym, upper


WORKER1 = ROOT / '.artifacts/port_maxwell_20261203/w1_cal_baselines'
ADAPTIVE = ROOT / 'research/port_maxwell_adaptive_20261208'
if str(WORKER1) not in sys.path:
    sys.path.insert(0, str(WORKER1))
from cal_core import five_initializer, sol_calibration
from cal_fixture import resistor_bank_actual
from four_shunt import fit_four_shunt, four_shunt_loads

spec = importlib.util.spec_from_file_location('paper1_adaptive_network', ADAPTIVE / 'network.py')
adaptive = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = adaptive
spec.loader.exec_module(adaptive)

TIME_BUDGET_SECONDS = 16.
REFERENCE_INTEGRATION_SECONDS = .040
SEED = 20261208


def rng_for(case, band, label):
    # A named state uses the same receiver direction across RF conditions and
    # competing protocols. Scalar SOLs and pilots have their own draws.
    words = list((case + ':' + label).encode('ascii'))
    return np.random.default_rng(np.random.SeedSequence([SEED, band, *words]))


def unit_noise(case, band, label, n):
    return adaptive.wave_noise(rng_for(case, band, label), n)[0]


@dataclass(frozen=True)
class Schedule:
    """One artificial VNA time budget, including all current switching."""

    full_states: int
    scalar_states: int
    ports: int
    pilot_share: float = 0.
    weights: tuple | None = None

    def details(self):
        overhead_full = adaptive.SWITCH_SECONDS + self.ports * adaptive.DRIVE_SECONDS
        overhead_scalar = adaptive.SWITCH_SECONDS + adaptive.DRIVE_SECONDS
        overhead = self.full_states * overhead_full + self.scalar_states * overhead_scalar
        pilot_total = self.pilot_share * TIME_BUDGET_SECONDS
        integration = TIME_BUDGET_SECONDS - pilot_total - overhead
        w = np.ones(self.full_states) if self.weights is None else np.asarray(self.weights)
        # A scalar SOL excitation consumes one source dwell. Each complete
        # matrix consumes one dwell per port and does not count reciprocals twice.
        total_source_weight = self.ports * w.sum() + self.scalar_states
        source = integration / total_source_weight
        precise_dwell = source * w
        if self.pilot_share:
            pilot_overhead = 6 * overhead_full
            pilot_dwell = (pilot_total - pilot_overhead) / (6 * self.ports)
            if pilot_dwell <= 0:
                raise ValueError('Adaptive pilot overhead consumes its allocated acquisition time.')
        else:
            pilot_overhead = pilot_dwell = 0.
        check = precise_dwell.sum() * self.ports + source * self.scalar_states + overhead
        check += 6 * self.ports * pilot_dwell + pilot_overhead
        if integration <= 0 or not np.isclose(check, TIME_BUDGET_SECONDS, rtol=0, atol=1e-11):
            raise ValueError('Invalid VNA integration ledger.')
        return {'full_states': self.full_states, 'scalar_states': self.scalar_states,
                'allocated_time_s': TIME_BUDGET_SECONDS, 'dwell_s': precise_dwell.tolist(),
                'scalar_dwell_s': source, 'pilot_dwell_s': pilot_dwell,
                'switch_and_settle_s': overhead + pilot_overhead}

    def sigma(self):
        details = self.details()
        full = SIGMA * np.sqrt(REFERENCE_INTEGRATION_SECONDS / np.array(details['dwell_s']))
        scalar = SIGMA * np.sqrt(REFERENCE_INTEGRATION_SECONDS / details['scalar_dwell_s'])
        pilot = details['pilot_dwell_s']
        return full, scalar, SIGMA * np.sqrt(REFERENCE_INTEGRATION_SECONDS / pilot) if pilot else None


def schedules(n):
    normal = Schedule(8, 0, n, weights=(.143,) * 5 + (.112, .112, .061))
    return {'oracle': Schedule(2, 0, n), 'stale_solt': Schedule(2, 0, n),
            'per_port_refresh': Schedule(2, 6 * n, n), 'shared_m_seven': Schedule(7, 0, n),
            'native_five': Schedule(6, 0, n), 'four_0p5': Schedule(5, 0, n),
            'four_1p0': Schedule(5, 0, n), 'shallow': normal, 'shallow_profile': normal,
            'deep_plain': normal, 'deep_fixed': normal,
            'deep_adaptive': Schedule(8, 0, n, adaptive.PILOT_SHARE, normal.weights)}


@dataclass(frozen=True)
class ErrorBox:
    direct: np.ndarray
    tracking: np.ndarray
    match: np.ndarray

    def matrix(self):
        return np.block([[self.direct, self.tracking], [self.tracking.T, self.match]])

    def sigma_max(self):
        return float(np.linalg.norm(self.matrix(), 2))

    def chart(self):
        n = len(self.direct)
        eye, zero = np.eye(n), np.zeros((n, n))
        dual = np.linalg.inv(self.tracking.T)
        embed = np.block([[self.tracking, self.direct @ dual], [zero, dual]])
        rematch = np.block([[eye, zero], [-self.match, eye]])
        to_power = np.block([[-eye, eye], [eye, eye]])
        return Chart.from_matrix(embed @ rematch @ to_power)

    def sol(self):
        reflect = np.array([-1., 0., 1.])[:, None]
        t = np.diag(self.tracking)
        return np.diag(self.direct) + t**2 * reflect / (1. - np.diag(self.match) * reflect)


def offdiag_peak(matrix):
    return float(np.abs(matrix - np.diag(matrix.diagonal())).max())


def passive_pair(case, frequency, regime, n):
    rng = rng_for(case, 0, 'hardware')
    eye = np.eye(n)
    generator = rng.normal(size=(n, n))
    skew = (generator - generator.T) / (2 * np.sqrt(n))
    phases = rng.uniform(-.7, .7, (3, n))
    amplitude = rng.uniform(.982, 1., n)
    raw = rng.normal(size=(n, n)) / np.sqrt(n)
    ohmic = .65 * eye + .17 * (raw @ raw.T)
    edges = eye - np.roll(eye, 1, axis=0)
    ring = edges.T @ edges

    def box(kind):
        shifted = kind != 'base'
        temp = kind == 'target'
        epsilon = .1 if shifted else 10**(-74/20)
        losses = amplitude * (.79 if shifted else .860) * (.965 if temp else 1.)
        tracking = losses[:, None] * np.exp(1j * frequency * (
            .15 + phases[0] + (.36 * phases[1] if shifted else 0.) + (.67 * phases[2] if temp else 0.)))[:, None]

        def coupled(gain):
            return tracking * np.linalg.solve(eye - gain * skew, eye + gain * skew)

        # Peak off-diagonal tracking is prescribed at the physical interface.
        # Orthogonal mixing gives the specified amplitude without adding gain.
        low, high = 0., .5
        if offdiag_peak(coupled(high)) < epsilon:
            raise ValueError('Requested cross coupling lies outside the frozen hardware curve.')
        for _ in range(28):
            mid = (low + high) * .5
            if offdiag_peak(coupled(mid)) < epsilon:
                low = mid
            else:
                high = mid
        t = coupled((low + high) * .5)
        d = np.diag(.026 * np.exp(1j * (phases[0] + .25*frequency)))
        q = np.diag(.058 * np.exp(-1j * (phases[1] + .16*frequency)))
        if shifted:
            d = d + (.007 + .006j * frequency) * (ring - 2*eye)
            q = q + (.005 - .009j * frequency) * (ring - 2*eye)
        if temp:
            d *= np.exp(.09j * frequency)
            q *= np.exp(-.13j * frequency)
        result = ErrorBox(d, t, q)
        if result.sigma_max() >= 1:
            raise ValueError('An RF error box introduces gain.')
        return result

    cold = box('base')
    live = cold if regime == 'R1' else box('live')
    target = live if regime != 'R3' else box('target')
    common = .014 * ohmic + (.002 - .003j * frequency) * ring
    jump = np.diag(rng.uniform(.035, .072, n)) + (.005 - .016j * frequency) * ring
    return cold, live, target, common, common + (jump if regime == 'R3' else 0.)


def sol_chart(box, sigma, case, band, epoch, archive):
    isolation = archive.direct - np.diag(archive.direct.diagonal())
    noisecase = rng_for(case, band, epoch + ':sol')
    q = box.sol()
    noise = (noisecase.standard_normal(q.shape) + 1j * noisecase.standard_normal(q.shape)) / np.sqrt(2)
    report = q + sigma * noise
    lft, _ = sol_calibration(report, isolation, prior_tracking=archive.tracking.diagonal())
    return Chart.from_matrix(lft), report


def fit_reciprocal(ideal, loads, waves, sigma, prior, *, four=False):
    """Fit the original complex independent-entry GLS, with paid-start selection."""
    started = perf_counter()
    init_audit, errors = {}, []
    proposals = []
    try:
        start, init_audit = (fit_four_shunt if four else five_initializer)(ideal, waves)
        proposals.append(('algebraic', start))
    except (ValueError, np.linalg.LinAlgError) as exc:
        errors.append(str(exc))
    proposals.append(('archived_rf', prior.matrix()))
    accepted = []
    for label, initializer in proposals:
        try:
            fit, report = adaptive.reciprocal_fit(loads, waves, initializer, float(sigma))
            chart = Chart.from_matrix(fit)
            if not np.isfinite(chart.array()).all():
                raise ValueError('Reciprocal fit is non-finite.')
            measured_rms = float(np.sqrt(np.mean(abs(upper(chart.apply(loads) - waves))**2)) / sigma)
            if not np.isclose(measured_rms, report['final_rms_sigma'], atol=1e-7, rtol=1e-5):
                raise ValueError('LFT conversion is inconsistent with the fitted raw wave.')
            accepted.append((measured_rms, label, chart, report))
            # Stop once a converged, receiver-level measurement fit is available.
            if measured_rms <= 1.55:
                break
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            errors.append(str(exc))
    if not accepted:
        raise ValueError('Neither reciprocal calibration start reached finite raw waves: ' + '; '.join(errors))
    _, label, chart, report = min(accepted, key=lambda row: row[0])
    init_audit = {key: val for key, val in init_audit.items() if np.isscalar(val)}
    report.update(start=label, errors=errors, initializer=init_audit,
                  seconds=perf_counter()-started,
                  denominator_condition=float(np.linalg.cond(chart.q)))
    return chart, report


def standards_and_series(case, band, n):
    ideal, characterized = adaptive.standards(n)
    four, offset = four_shunt_loads(n)
    four = np.asarray(four)
    physical = {}
    for tol, label in ((.005, 'four_0p5'), (.01, 'four_1p0')):
        rng = rng_for(case, 0, 'four_resistor_values')
        with_offset = resistor_bank_actual(four + offset, tol, rng)
        physical[label] = (with_offset - with_offset[0], with_offset[0])
    # The TE impedance contains the electrically inductive aperture self-term.
    # The chosen passive series bank spans that observed physical scale.
    base = (8., 21.) if case.startswith('TE') else (.55, 1.65)
    series = np.asarray(base)[:, None, None] * np.diag(np.linspace(.8, 1.22, n))
    return ideal, characterized, four, physical, series, adaptive.mixed_bridge(n)
