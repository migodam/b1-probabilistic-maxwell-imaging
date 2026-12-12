"""Offline. Recombine the saved 24³ scattering matrices, preserving thermal draws."""
from common import (np, RUN, DATA, COUNT, TARGETS, FIT_FREQS, ACTIVE, ids, coded, load_states,
                    write_json, write_npz)
from design import _distinct_codes, wave_noise
from time import perf_counter


def main():
    start = perf_counter()
    with np.load(DATA/'legal'/'design.npz') as d:
        code = d['codes']
        gamma = d['gamma'][:4]
        background = d['background_s']
        assert int(d['n_truth']) == 24 and int(d['n']) == 12
        np.testing.assert_allclose(gamma, [load_states(code, f) for f in FIT_FREQS])
    new = _distinct_codes(np.random.default_rng(261212499), 12, 24, exclude=code)
    assert len({tuple(r) for r in np.vstack([code,new])}) == 48
    write_npz(RUN/'legal'/'design.npz', gamma=gamma, background=background,
              new_gamma=np.array([load_states(new, f) for f in FIT_FREQS]),
              fit_codes=code, new_codes=new)
    choices = np.random.default_rng(261212498).permutation(COUNT)
    tags = []
    # The order, location and salt are fixed across frequencies and all paired arms.
    for a, (name, mode, kind, k) in enumerate(ids()):
        index = int(choices[a])
        rng = np.random.default_rng(261212410 + TARGETS.index(name))
        order = rng.permutation(24)
        post = rng.integers(12, size=24)
        change = rng.integers(1, 3, size=24)
        sign = rng.choice([-1.,1.], size=24)
        mask = (order[:k], post[:k])
        with np.load(DATA/'legal'/f'{name}.npz') as d:
            y, sigma = d['coded_70'], float(d['coded_sigma_70'])
        with np.load(DATA/'vault'/f'{name}.npz') as d:
            s, tol, clean = d['fine_s'][:4,:16,:16], d['tolerance'], d['coded_clean']
        assert s.shape == (4,16,16)
        noise = y - clean
        tol = tol if mode == 'parent' else None
        bad, good, held, load_error = [], [], [], []
        for ss, f in zip(s, FIT_FREQS):
            g = load_states(code, f, tol)
            b = g.copy()
            if kind == 'jump':
                b[mask] *= np.exp(1j*np.deg2rad(15)*sign[:k])
            if kind == 'stuck':
                changed = code.copy()
                changed[mask] = (code[mask] + change[:k]) % 3
                b = load_states(changed, f, tol)
            assert np.count_nonzero(b != g) == k
            good.append(coded(ss, g))
            bad.append(coded(ss, b))
            held.append(coded(ss, load_states(new, f, tol)))
            load_error.append(b-g)
        good, bad, held = map(np.array,(good, bad, held))
        delta = bad - good
        if mode == 'parent':
            np.testing.assert_allclose(good, clean, atol=2e-13, rtol=0)
            observed = y + delta
        else:
            observed = good + noise + delta
        np.testing.assert_allclose(observed - bad, noise, atol=2e-13, rtol=0)
        if k == 0 and mode == 'parent':
            assert np.array_equal(observed, y)
        rng2 = np.random.default_rng(261212460 + TARGETS.index(name))
        other = held + sigma*np.array([wave_noise(rng2,24,4) for _ in FIT_FREQS])
        write_npz(RUN/'legal'/f'{index:03d}.npz', y=observed, sigma=sigma)
        write_npz(RUN/'offline'/f'{index:03d}.npz', s=s, clean=good, delta=delta,
                  held=held, measured=other, gamma_delta=load_error,
                  order=order[:k], hidden=post[:k], state_delta=change[:k], sign=sign[:k])
        tags.append(dict(index=index, name=name, mode=mode, kind=kind, k=k,
                         observation_id=f'pm_highres3d_20261211_{name}_70_coded'))
    write_json(RUN/'offline'/'labels.json', tags)
    print(f'{len(tags)} anonymous inputs generated. Wall {perf_counter()-start:.3f} s.')


if __name__ == '__main__':
    main()
