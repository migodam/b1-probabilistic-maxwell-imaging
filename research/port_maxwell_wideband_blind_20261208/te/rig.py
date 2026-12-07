"""Shared legal geometry, ports, loading, and native complex-wave contract."""
import numpy as np
from scipy.linalg import inv

LENGTH = 1.10
ROI = .235
BACKGROUND = 1 + .10j
SIGMA = 2e-4
FREQUENCIES = (.88, 1., 1.12, 1.18)
ANGLES = 2*np.pi*np.arange(8)/8 + .072
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
CENTERS = (.404 + .010*(-1.)**np.arange(8))[:, None] * DIRECTIONS
FIT_STATIONS = np.array([0, 1, 3, 4, 5, 7])
HOLD_STATIONS = np.array([2, 6])
FIT = (2*FIT_STATIONS[:, None] + np.arange(2)).ravel()
HOLD = (2*HOLD_STATIONS[:, None] + np.arange(2)).ravel()
ALL = np.arange(16)
BLOCKS = ('train_same', 'train_cross', 'h1_same', 'h1_cross', 'h2_same', 'h2_cross')


def port_profiles(kind, x, y, weight, component=None):
    profiles = []
    for mode in ALL if component is None else ALL[component::2]:
        station, axis = divmod(mode, 2)
        cx, cy = CENTERS[station]
        radius = .064 if kind == 'te' else .047
        if kind == 'tm':
            tx, ty = -DIRECTIONS[station, 1], DIRECTIONS[station, 0]
            cx, cy = np.array([cx,cy]) + (-1.)**axis * .036 * np.array([tx,ty])
        profile = np.maximum(1 - ((x-cx)**2+(y-cy)**2)/radius**2, 0.)**4
        profiles.append(profile / np.sum(profile*weight))
    return np.stack(profiles, axis=-1)


def loading(changed):
    # Keep the station partitions disconnected in the known local board,
    # so direct training injections do not include reserved source modes.
    matrix = np.diag(np.where(np.isin(ALL, FIT), .055, .40 if changed else .22)).astype(complex)
    for stations in (FIT_STATIONS, HOLD_STATIONS):
        for s, t in zip(stations, np.roll(stations, 1 if changed else 0)):
            a, b = 2*s, 2*t+1
            e = np.eye(16)[a]-np.eye(16)[b]
            matrix += (.027+.036j if changed else .018+.015j) * np.outer(e,e)
    return matrix


def scattering(impedance, f, part, differential=False):
    active = HOLD if part == 'h1' else FIT
    u = inv(impedance)
    n = u + loading(f == FREQUENCIES[-1])
    terminated = n + np.diag(np.isin(ALL, active).astype(float))
    drive = np.linalg.solve(terminated, np.eye(16)[:, active])
    wave = 2 * drive[active] - np.eye(len(active))
    # dS = 2 (U A^-1 Q)^T dZ (U A^-1 Q), by reciprocal symmetry.
    return (wave, u @ drive) if differential else wave


def split_wave(wave, branch):
    n = len(wave)
    ii, jj = np.triu_indices(n)
    same = (ii-jj)%2 == 0
    return {f'{branch}_same': wave[ii[same],jj[same]],
            f'{branch}_cross': wave[ii[~same],jj[~same]]}


def wave_blocks(impedance, f):
    if f == FREQUENCIES[-1]:
        return split_wave(scattering(impedance,f,'h2'), 'h2')
    return split_wave(scattering(impedance,f,'train'), 'train') | split_wave(scattering(impedance,f,'h1'), 'h1')


def rms(a):
    return float(np.sqrt(np.mean(abs(a)**2)))
