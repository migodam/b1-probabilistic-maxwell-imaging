"""Noisy training ports shared by the DIR1 inversion engines."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Observation:
    k0: float
    roi: np.ndarray
    sources: np.ndarray
    receivers: np.ndarray
    receiver_directions: np.ndarray
    source_kind: str
    measured: dict
    sigma: dict
    gains: dict
    masks: dict
    epsilon_bounds: tuple = (1.0, 8.0)

    @property
    def wavelength(self):
        return 2 * np.pi / self.k0

    @classmethod
    def read(cls, path, mode):
        pols = ('TM',) if mode == 'tm' else ('TM', 'TE')
        with np.load(path, allow_pickle=False) as data:
            kind = str(data['source_kind'].item()) if 'source_kind' in data else 'plane'
            if kind not in ('plane', 'point'):
                raise ValueError(f'unsupported source_kind: {kind}')
            sources = np.asarray(data['incident_directions' if kind == 'plane'
                                      else 'source_positions'], dtype=float)
            receivers = np.asarray(data['receiver_points'], dtype=float)
            if 'receiver_directions' in data:
                radial = np.asarray(data['receiver_directions'], dtype=float)
            else:
                radial = receivers / np.linalg.norm(receivers, axis=1, keepdims=True)
            roi, k0 = np.asarray(data['roi'], dtype=float), float(data['k0'])
            epsilon_bounds = tuple(np.asarray(data['epsilon_bounds'], dtype=float)) if 'epsilon_bounds' in data else (1.0, 8.0)
            if (len(epsilon_bounds) != 2 or epsilon_bounds[0] != 1.0 or
                    not 1.0 < epsilon_bounds[1] <= 8.0):
                raise ValueError('epsilon_bounds must be [1, upper] with 1 < upper <= 8')
            measured, sigma, masks, gains = {}, {}, {}, {}
            for pol in pols:
                suffix = pol.lower()
                measured[pol] = np.asarray(data[f'train_{suffix}'], dtype=complex)
                sigma[pol] = float(data[f'sigma_{suffix}'])
                field_shape = (len(sources), len(receivers))
                mask_key, gain_key = f'mask_{suffix}', f'source_gains_{suffix}'
                masks[pol] = (np.asarray(data[mask_key], dtype=bool) if mask_key in data
                              else np.ones(field_shape, dtype=bool))
                gains[pol] = (np.asarray(data[gain_key], dtype=complex) if gain_key in data
                              else np.ones(len(sources), dtype=complex))
                if measured[pol].shape != field_shape or masks[pol].shape != field_shape:
                    raise ValueError(f'{pol} TRAIN and its mask need shape {field_shape}')
                if gains[pol].shape != (len(sources),) or not np.isfinite(gains[pol]).all():
                    raise ValueError(f'{pol} source gains must be finite and indexed by source')
                if sigma[pol] <= 0 or not np.isfinite(sigma[pol]) or not masks[pol].any():
                    raise ValueError(f'{pol} needs positive real-component noise scale and valid ports')
                if not np.isfinite(measured[pol][masks[pol]]).all():
                    raise ValueError(f'{pol} has nonfinite samples on valid TRAIN ports')
            if roi.shape != (4,) or k0 <= 0 or not np.isfinite(roi).all() or not np.isfinite(k0):
                raise ValueError('invalid ROI or wavenumber')
            if not roi[0] < roi[1] or not roi[2] < roi[3]:
                raise ValueError('ROI intervals must have positive width')
            if (sources.ndim != 2 or sources.shape[1] != 2 or
                    receivers.ndim != 2 or receivers.shape[1] != 2 or radial.shape != receivers.shape):
                raise ValueError('source and receiver coordinates need two dimensions')
            if not all(np.isfinite(a).all() for a in (sources, receivers, radial)):
                raise ValueError('acquisition coordinates must be finite')
        return cls(k0, roi, sources, receivers, radial, kind, measured, sigma, gains, masks, epsilon_bounds)

    def metric(self, arrays):
        return np.concatenate([arrays[pol][self.masks[pol]] / self.sigma[pol] for pol in self.measured],
                              axis=0)

    def ports(self, pol, sources=None, kind=None):
        from incident import Ports

        radial = self.receiver_directions
        antenna = np.column_stack((-radial[:, 1], radial[:, 0]))
        return Ports(self.sources if sources is None else sources, self.receivers,
                         pol, source_kind=self.source_kind if kind is None else kind,
                         receiver_directions=antenna)
