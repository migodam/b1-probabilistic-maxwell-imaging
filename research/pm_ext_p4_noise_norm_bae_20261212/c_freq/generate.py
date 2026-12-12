"""Create isolated observation arrays and a distinct score vault. No inversion."""
from freq_paths import OUT, BASE, OBS, SAMPLES
from b_regime3_run import DESIGN, F, SIGMA, np, circuit, board, feed, handoff, receive, fresh_noise
import json

def generate():
    if (OUT/'closed.json').exists():
        raise RuntimeError('Choose another PM_FREQ_RUN for a new run. Existing predictions were closed.')
    for name in ['in', 'vault', 'pred']:
        (OUT/name).mkdir(exist_ok=True, parents=True)
    manifest = []
    for i, design in enumerate(DESIGN['new_circuits']):
        obs = OBS[i]
        assert obs == design['id'] + '__matched_1x'
        n = design['ports']
        source = BASE / obs / 'raw.npz'
        if source.is_file():
            with np.load(source, allow_pickle=False) as z:
                assert np.array_equal(z['frequency_hz'], F)
                raw, clean = z['legal_raw_wave'], z['offline_clean_wave']
                q, bg, held = z['offline_target_q'], z['offline_background_q'], z['offline_x_holdout']
            route = 'archived'
        else:
            q, bg = (circuit(design, bit) for bit in (True, False))
            online, wires = board(n, online=True), feed(F,n,2)
            clean = receive(online, wires, q)
            raw = clean + SIGMA*fresh_noise(clean, design['seed'])
            held = handoff(n, online, wires, q)
            route = 'deterministic_parent_regeneration'
        check = float(np.max(abs(raw - (clean + SIGMA*fresh_noise(clean, design['seed'])))))
        assert check < 1e-13, check
        chosen = np.random.default_rng(2026121204+i).choice(np.arange(1, len(F)-1), 2, replace=False)
        draws = [raw]
        for k in range(1,3):
            v = raw.copy()
            for j, idx in enumerate(chosen[:k]):
                v[-1,idx] += clean[-1,idx] * np.expm1(1j*np.deg2rad(15*(-1)**j))
            draws.append(v)
        v = raw.copy()
        v[-1,:-1] += np.diff(clean[-1], axis=0)
        draws.append(v)
        draws.extend([clean+SIGMA*fresh_noise(clean, 12120400+10*i+r) for r in range(1,4)])
        assert len(draws) == len(SAMPLES)
        assert all(np.array_equal(d[:-1],raw[:-1]) for d in draws[:4])
        np.savez_compressed(OUT/'in'/f'{i}.npz', waves=np.stack(draws))
        np.savez_compressed(OUT/'vault'/f'{i}.npz', q=q, bg=bg, x=held, jumped=chosen)
        manifest.append(dict(i=i, observation_id=obs, generation=route, noise_seed=design['seed'],
                             max_parent_noise_mismatch=check, indices=chosen.tolist(), MHz=(F[chosen]/1e6).tolist()))
    (OUT/'vault'/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Generated {len(OBS)} inputs of {len(SAMPLES)} paired sweeps. {OUT}')

if __name__ == '__main__':
    generate()
