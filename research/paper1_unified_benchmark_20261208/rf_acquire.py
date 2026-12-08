"""Replay passive RF observations on the twelve independent full-wave materials."""

import os
for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True

import numpy as np

from rf_observation import (ACTIVE, DEFAULT_DIRECTORY, FREQUENCIES, METHODS, REGIMES, ROOT, SIGMA,
                            TE_CASES, VECTOR_CASES, Chart, active_inputs, reduce_ports, sym, upper)
from rf_models import (TIME_BUDGET_SECONDS, adaptive, fit_reciprocal, offdiag_peak, passive_pair,
                       schedules, sol_chart, standards_and_series, unit_noise)


WIDEBAND = ROOT / 'research/port_maxwell_wideband_blind_20261208'
spec = importlib.util.spec_from_file_location('paper1_te_rig', WIDEBAND / 'te/rig.py')
te_rig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(te_rig)
spec = importlib.util.spec_from_file_location('paper1_mac_memory_slot', WIDEBAND / 'em/mac_memory_slot.py')
memory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory)


def archive(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def save_npz(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'.{os.getpid()}.part.npz')
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def json_default(value):
    if np.isscalar(value):
        return value.item()
    raise TypeError(type(value).__name__)


def legal_metadata(report):
    """Keep pay-per-read bookkeeping and fit diagnostics in the online packet."""
    visible = {'case': report['case'], 'regime': report['regime'], 'sigma_40ms': report['sigma_40ms'],
               'seconds_per_frequency': report['seconds_per_frequency'], 'methods': {}}
    hidden = {'new_raw_grid_rms_base_sigma', 'new_raw_grid_rms_paid_sigma', 'clean_training_sigma_max'}
    for name, details in report['methods'].items():
        allowed = dict(details)
        allowed['bands'] = [{key: value for key, value in band.items() if key not in hidden}
                            for band in allowed['bands']]
        visible['methods'][name] = allowed
    return json.dumps(visible, default=json_default)


@dataclass
class Reference:
    z_background: np.ndarray
    z_target: np.ndarray
    z_alternate: np.ndarray | None
    active_port_index: np.ndarray
    active_load: np.ndarray
    reserve_load: np.ndarray
    manifest: dict


def load_reference(case):
    if case in TE_CASES:
        directory = WIDEBAND / 'te'
        qual = json.loads((directory / 'qualification.json').read_text())['object'][case]['te']
        if qual['status'] != 'qualified':
            raise ValueError(f'{case} is outside the qualified TE set.')
        native = archive(directory / 'legal/te_reference.npz')['empty'][:len(FREQUENCIES)]
        sources = [directory / 'reference' / f'n320_f{f:.2f}_{case}.npz' for f in FREQUENCIES]
        alternate = [directory / 'reference' / f'n240_f{f:.2f}_{case}.npz' for f in FREQUENCIES]
        z, alt = [np.stack([archive(path)['te'] for path in rows]) for rows in (sources, alternate)]
        ports, idle = te_rig.FIT, te_rig.HOLD
        loading = te_rig.loading(False)
        background_pad = loading[np.ix_(ports, ports)]
        reserve = loading[np.ix_(idle, idle)]
        return Reference(native, z, alt, ports, np.stack([background_pad] * len(z)),
                         np.stack([reserve] * len(z)), {'original_qualification': qual,
                         'reference': [str(path.relative_to(ROOT)) for path in sources],
                         'alternate': [str(path.relative_to(ROOT)) for path in alternate],
                         'holdout': str((directory / 'scoring' / f'{case}_te.npz').relative_to(ROOT))})
    directory = WIDEBAND / 'em'
    qual = json.loads((directory / 'qualified/qualification.json').read_text())[case]
    if not qual['qualified']:
        raise ValueError(f'{case} is outside the qualified PEC set.')
    source = directory / 'qualified/sealed' / f'{case}.npz'
    data = archive(source)
    keys = ('T88', 'T100', 'T112')
    native = np.stack([data[f'{b}_zb'] for b in keys])
    z = native + np.stack([data[f'{b}_dz'] for b in keys])
    alternate = [directory / 'blind_data/reference' / qual['blocks'][block]['comparisons']
                 ['pulse_surface']['archives'][-1] for block in keys]
    alt_arrays = [archive(path) for path in alternate]
    alt = np.stack([item['z'] + item['dz'] for item in alt_arrays])
    n = native.shape[-1]
    return Reference(native, z, alt, np.arange(n), np.zeros_like(native), np.zeros((len(z), 0, 0)),
                     {'original_qualification': {b: q['max_sigma'] for b, q in qual['blocks'].items()},
                      'reference': str(source.relative_to(ROOT)),
                      'alternate': [str(path.relative_to(ROOT)) for path in alternate],
                      'holdout': str(source.relative_to(ROOT))})


def waves_with_noise(chart, inputs, sigma, labels, case, band):
    clean = chart.apply(inputs)
    draws = np.stack([unit_noise(case, band, label, clean.shape[-1]) for label in labels])
    return clean + np.asarray(sigma)[..., None, None] * draws, clean


class Acquirer:
    def __init__(self, reference, case, regime, band, hardware_frequency=None):
        self.case, self.regime, self.band = case, regime, band
        idx = reference.active_port_index
        load = reference.reserve_load[band]
        self.zb = reduce_ports(reference.z_background[band], idx, load)
        self.zt = reduce_ports(reference.z_target[band], idx, load)
        self.za = None if reference.z_alternate is None else reduce_ports(reference.z_alternate[band], idx, load)
        self.ub, self.ut = np.linalg.inv(self.zb), np.linalg.inv(self.zt)
        self.n = len(self.zb)
        self.zeros = np.zeros((self.n, self.n), complex)
        f = FREQUENCIES[band] if hardware_frequency is None else hardware_frequency
        self.cold, self.box_b, self.box_t, pb, pt = passive_pair(case, f, regime, self.n)
        self.pb = pb + reference.active_load[band]
        self.pt = pt + reference.active_load[band]
        self.absolute_b, self.absolute_t = self.box_b.chart(), self.box_t.chart()
        self.relative_b = self.absolute_b.shift(self.ub + self.pb)
        self.target = self.absolute_t.shift(self.ut + self.pt)
        self.alternate = None if self.za is None else self.absolute_t.shift(np.linalg.inv(self.za) + self.pt)
        self.archive, self.solt_archive = sol_chart(self.cold, 0., case, band, 'cold', self.cold)
        self.nominal = self.archive.shift(self.ub + self.pb)
        self.ideal, self.loads, self.four, self.four_actual, self.series, self.bridge = standards_and_series(case, band, self.n)
        self.schedule = schedules(self.n)
        self.cache = {}
        self.special = {}

    def measure(self, chart, loads, std, labels):
        return waves_with_noise(chart, loads, std, labels, self.case, self.band)

    def label_bank(self, base, count):
        return tuple(f'{base}:{j}' for j in range(count))

    def bank(self, epoch, count, std, *, offset=None, four_actual=None, pilot=False):
        chart = self.relative_b if epoch == 'background' else self.target
        if offset is not None:
            chart = chart.shift(offset)
        loads = self.loads if four_actual is None else four_actual
        labels = self.label_bank(('pilot:' if pilot else '') + epoch, count)
        return self.measure(chart, loads, std, labels)

    def off(self, chart, std, epoch):
        return self.measure(chart, self.zeros[None], std, (f'{epoch}:0',))

    def paid_fit(self, ideal, loads, waves, sigma, prior=None, *, is_four=False):
        return fit_reciprocal(ideal, loads, waves, sigma, self.nominal if prior is None else prior, four=is_four)

    def empty_record(self, chart, y, clean, reference, sigma, **kwargs):
        defaults = dict(effective_impedance=self.zb, series=self.series, bridge=self.bridge,
                        compensation=np.zeros_like(self.series), tail=self.zeros,
                        anchors=np.zeros((0, self.n, self.n)), anchor_wave=np.zeros((0, self.n, self.n)),
                        anchor_sigma=np.zeros(0), diagnostics={})
        defaults.update(kwargs)
        return dict(chart=chart.array(), wave=upper(y), science_clean=clean, alternate_clean=reference,
                    sigma=np.atleast_1d(sigma), **defaults)

    def solve_direct(self, method, std, scalar_std):
        offset = 0.
        if method.startswith('four'):
            actual, offset = self.four_actual[method]
            anchors, _ = self.bank('background', 4, std[0], offset=offset, four_actual=actual)
            chart, audit = self.paid_fit(self.four, self.four, anchors, std[0],
                                         self.nominal.shift(offset), is_four=True)
            y, clean = self.off(self.target.shift(offset), std[-1], 'target')
            alt = None if self.alternate is None else self.alternate.shift(offset).apply(self.zeros[None])
            self.special[f'{method}__actual_loads'] = actual
            self.special[f'{method}__actual_offset'] = offset
            return self.empty_record(chart, y, clean, alt, std[-1], anchors=self.four,
                                     anchor_wave=anchors, anchor_sigma=np.full(4, std[0]), diagnostics=audit)
        y, clean = self.off(self.target, std[-1], 'target')
        alt = None if self.alternate is None else self.alternate.apply(self.zeros[None])
        if method in ('stale_solt', 'per_port_refresh', 'oracle'):
            empty, _ = self.off(self.relative_b, std[0], 'background')
            charts = (self.archive, self.archive)
            audit = {'known_target_rf': method == 'oracle'}
            if method == 'per_port_refresh':
                fb, sol_b = sol_chart(self.box_b, scalar_std, self.case, self.band, 'background', self.cold)
                ft, sol_t = sol_chart(self.box_t, scalar_std, self.case, self.band, 'target', self.cold)
                charts = (fb, ft)
                self.special['per_port_refresh__sol_background'] = sol_b
                self.special['per_port_refresh__sol_target'] = sol_t
            if method == 'oracle':
                charts = (self.absolute_b.shift(self.pb), self.absolute_t.shift(self.pt))
            estimate_background = charts[0].inverse(empty[0])
            chart = charts[1].shift(estimate_background)
            self.special[f'{method}__base_off'] = empty[0]
            return self.empty_record(chart, y, clean, alt, std[-1], diagnostics=audit)
        anchor_wave, _ = self.bank('background', 5, std[0])
        chart, audit = self.paid_fit(self.ideal, self.loads, anchor_wave, std[0])
        effective = self.zb
        if method == 'shared_m_seven':
            effective_u = self.ub + self.pb
            offset_s = np.linalg.inv(np.linalg.inv(effective_u) + self.series[1]) - effective_u
            series_wave, _ = self.measure(self.relative_b, offset_s[None], std[5], ('background:series',))
            effective = adaptive.positive_series_root(chart.inverse(series_wave[0]), self.series[1])
            audit['series_impedance_min_hermitian'] = float(np.linalg.eigvalsh(effective.real)[0])
            self.special['shared_m_seven__series_wave'] = series_wave
        return self.empty_record(chart, y, clean, alt, std[-1], effective_impedance=effective,
                                 anchor_wave=anchor_wave, anchors=self.loads,
                                 anchor_sigma=np.full(5, std[0]), diagnostics=audit)

    def target_fit(self, std, pilot=False):
        key = (float(std), pilot)
        if key not in self.cache:
            paid, _ = self.bank('target', 5, std, pilot=pilot)
            chart, audit = self.paid_fit(self.ideal, self.loads, paid, std)
            self.cache[key] = (chart, paid, audit)
        return self.cache[key]

    def solve_active(self, method, std, pilot_std):
        reused = (float(std[0]), False) in self.cache
        chart, anchors, audit = self.target_fit(std[0])
        audit = dict(audit)
        audit['reused_seconds'] = float(audit['seconds'] if reused else 0.)
        zero_comp = np.zeros_like(self.series)
        comp = zero_comp.copy()
        actual_tail = self.pt if method.startswith('shallow') else self.zeros
        assumed_tail = self.pb if method.startswith('shallow') else self.zeros
        guard = np.ceil(np.diag(np.linalg.inv(self.series[1])) / adaptive.SHUNT_STEP) * adaptive.SHUNT_STEP
        guard0 = np.ceil(np.diag(np.linalg.inv(self.series[0])) / adaptive.SHUNT_STEP) * adaptive.SHUNT_STEP
        fixed = np.stack((np.diag(guard0), np.diag(guard)))
        if method == 'deep_fixed':
            comp = fixed
        if method == 'deep_adaptive':
            start = perf_counter()
            pilot, paid, pilot_audit = self.target_fit(pilot_std, pilot=True)
            pilot_input = adaptive.series_delta(self.zt, self.series[1]) + fixed[1]
            yp, _ = self.measure(self.target, pilot_input[None], pilot_std, ('pilot:series',))
            error = None
            try:
                rough_z = adaptive.positive_series_root(pilot.inverse(yp[0]) - fixed[1], self.series[1])
                comp, choice = adaptive.choose_compensations(rough_z, self.series, self.loads, pilot,
                                                             std[0], std[5:])
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                comp = fixed
                choice = {}
                error = str(exc)
            audit.update(pilot=pilot_audit, pilot_fallback=error, choice=choice,
                         pilot_wall_seconds=perf_counter()-start)
            self.special['deep_adaptive__pilot_anchors'] = paid
            self.special['deep_adaptive__pilot_science_wave'] = yp
        inputs = active_inputs(self.zt, self.series, comp, self.bridge, actual_tail)
        scientific_labels = ('target:science:series1', 'target:science:series2', 'target:science:bridge')
        y, clean = self.measure(self.target, inputs, std[5:], scientific_labels)
        alt = None if self.alternate is None else self.alternate.apply(
            active_inputs(self.za, self.series, comp, self.bridge, actual_tail))
        return self.empty_record(chart, y, clean, alt, std[5:], compensation=comp, tail=assumed_tail,
                                 anchors=self.loads, anchor_wave=anchors, anchor_sigma=np.full(5, std[0]),
                                 diagnostics=audit)

    def instrument_audit(self):
        def db(x):
            return float(20*np.log10(x))
        return {'background_tracking_cross_db': db(offdiag_peak(self.box_b.tracking)),
                'target_tracking_cross_db': db(offdiag_peak(self.box_t.tracking)),
                'cold_sigma_max': self.cold.sigma_max(), 'background_box_sigma_max': self.box_b.sigma_max(),
                'target_box_sigma_max': self.box_t.sigma_max(), 'pad_jump_norm': float(np.linalg.norm(self.pt-self.pb)),
                'minimum_background_hermitian_z': float(np.linalg.eigvalsh(self.zb.real)[0]),
                'minimum_target_hermitian_z': float(np.linalg.eigvalsh(self.zt.real)[0])}

    def method(self, method):
        started = perf_counter()
        std, scalar, pilot = self.schedule[method].sigma()
        if method in ACTIVE:
            row = self.solve_active(method, std, pilot)
        else:
            row = self.solve_direct(method, std, scalar)
        diagnostics = row.pop('diagnostics')
        elapsed = perf_counter() - started
        # Shared calibration is cached for the paired bench. An actual deployment
        # pays the cal fit once in each method's elapsed-time ledger.
        elapsed += diagnostics.pop('reused_seconds', 0.)
        private = {'science_clean': row.pop('science_clean')}
        alt = row.pop('alternate_clean')
        if alt is not None:
            private['alternate_clean'] = alt
            by_state = np.sqrt(np.mean(abs(upper(private['science_clean'] - alt))**2, axis=1))
            diagnostics['new_raw_grid_rms_base_sigma'] = (by_state / SIGMA).tolist()
            diagnostics['new_raw_grid_rms_paid_sigma'] = (by_state / row['sigma']).tolist()
        diagnostics['clean_training_sigma_max'] = float(np.linalg.svd(private['science_clean'], compute_uv=False).max())
        diagnostics['seconds_complete'] = elapsed
        if method == 'shallow_profile':
            row['wave'] = np.concatenate((row['wave'], np.zeros_like(row['wave'][:1])))
            row['sigma'] = np.r_[row['sigma'], 1.]
        return row, private, diagnostics


def build_case(case, regime, reference, directory, *, frequencies=FREQUENCIES, hardware_frequencies=None):
    case_key = f'{case}__{regime}'
    hardware_frequencies = frequencies if hardware_frequencies is None else hardware_frequencies
    if not len(reference.z_background) == len(reference.z_target) == len(frequencies) == len(hardware_frequencies):
        raise ValueError('The frequency declarations must describe the archived physical matrices.')
    fits = [Acquirer(reference, case, regime, k, hardware_frequency=f) for k,f in enumerate(hardware_frequencies)]
    legal = dict(case=case, regime=regime, frequencies=frequencies,
                 z_background=reference.z_background, active_port_index=reference.active_port_index,
                 zero_impedance=np.stack([fit.zb for fit in fits]), reserve_load=reference.reserve_load)
    private = dict(z_reference=reference.z_target,
                   effective_z_reference=np.stack([fit.zt for fit in fits]),
                   clean_target_chart=np.stack([fit.target.array() for fit in fits]),
                   clean_absolute_target_chart=np.stack([fit.absolute_t.array() for fit in fits]),
                   board_shunt_background=np.stack([fit.pb for fit in fits]),
                   board_shunt_target=np.stack([fit.pt for fit in fits]))
    if reference.z_alternate is not None:
        private['z_reference_alternate'] = reference.z_alternate
    report = {'case': case, 'regime': regime, 'sigma_40ms': SIGMA, 'seconds_per_frequency': TIME_BUDGET_SECONDS,
              'reference': reference.manifest, 'box': [f.instrument_audit() for f in fits], 'methods': {}}
    for method in METHODS:
        rows, truths, audits = [], [], []
        failed = None
        before = perf_counter()
        for k, fitted in enumerate(fits):
            try:
                row, truth, audit = fitted.method(method)
                rows.append(row)
                truths.append(truth)
                audits.append(audit)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                failed = f'{frequencies[k]}: {exc}'
                break
        metadata = {'failed': failed is not None, 'bands': audits,
                    'seconds': float(sum(row['seconds_complete'] for row in audits)),
                    'schedule': fits[0].schedule[method].details()}
        if failed is not None:
            metadata.update(reason=failed, failure_paid_seconds=float(perf_counter()-before))
        else:
            for key in rows[0]:
                legal[f'{method}__{key}'] = np.stack([row[key] for row in rows])
            for key in truths[0]:
                private[f'{method}__{key}'] = np.stack([row[key] for row in truths])
        report['methods'][method] = metadata
    for key in fits[0].special:
        if all(key in row.special for row in fits):
            if '__actual_' in key:
                private[key] = np.stack([row.special[key] for row in fits])
            else:
                legal[key] = np.stack([row.special[key] for row in fits])
    legal['metadata'] = legal_metadata(report)
    private['metadata'] = json.dumps(report, default=json_default)
    save_npz(directory / 'sealed' / f'{case_key}.npz', private)
    save_npz(directory / 'legal' / f'{case_key}.npz', legal)
    destination = directory / 'audits' / f'{case_key}.json'
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix(f'.{os.getpid()}.part.json')
    temporary.write_text(json.dumps(report, indent=2, default=json_default) + '\n')
    temporary.replace(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', nargs='+', choices=TE_CASES + VECTOR_CASES, default=TE_CASES + VECTOR_CASES)
    parser.add_argument('--regime', nargs='+', choices=REGIMES, default=REGIMES)
    parser.add_argument('--directory', type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument('--replace', action='store_true')
    args = parser.parse_args()
    memory.reserve_mac_memory_slot('Paired Port–Maxwell RF calibration')
    for case in args.case:
        reference = load_reference(case)
        for regime in args.regime:
            if not args.replace and (args.directory / 'audits' / f'{case}__{regime}.json').is_file():
                continue
            started = perf_counter()
            result = build_case(case, regime, reference, args.directory)
            print(case, regime, round(perf_counter()-started, 3), 's',
                  {method: row['reason'] for method, row in result['methods'].items() if row['failed']}, flush=True)


if __name__ == '__main__':
    main()
