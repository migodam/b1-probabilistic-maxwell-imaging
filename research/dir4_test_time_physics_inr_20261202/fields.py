"""Real bounded coordinate fields, physical-output bandwidth control and cell quadrature."""
from dataclasses import dataclass
from math import log, pi

import numpy as np
import torch
from torch import nn
from torch.func import functional_call


def _logit(p):
    return log(p / (1. - p))


def _frequency_bank(generator):
    rings = []
    for band in range(1, 9):
        ring = [(x, y) for x in range(0, band+1) for y in range(-band, band+1)
                if (x > 0 or y > 0) and max(x, abs(y)) == band]
        order = torch.randperm(len(ring), generator=generator)[:8].tolist()
        rings.extend(ring[i] for i in order)
    return torch.tensor(rings, dtype=torch.float64)


class Field(nn.Module):
    """One field per object. No weights from another observation."""
    def __init__(self, name, upper, seed=20261202, initial=.10, *, n=None):
        super().__init__()
        self.name, self.upper = name, upper
        self.initial = min(initial, upper*.25)
        self.start_logit = _logit(self.initial / upper)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(seed)
            if name in ("rff", "levelset", "fourier"):
                self.register_buffer("freq", _frequency_bank(gen))
                features = 2 + 2*len(self.freq)
                if name == "fourier":
                    self.output = nn.Linear(features-2, 1, dtype=torch.float64)
                else:
                    self.trunk = nn.Sequential(nn.Linear(features, 32, dtype=torch.float64), nn.Tanh(),
                                               nn.Linear(32, 32, dtype=torch.float64), nn.Tanh())
                    self.output = nn.Linear(32, 2 if name == "levelset" else 1, dtype=torch.float64)
                nn.init.zeros_(self.output.weight)
                nn.init.zeros_(self.output.bias)
                with torch.no_grad():
                    p = (2 if name == "levelset" else 1) * self.initial / upper
                    self.output.bias[-1] = _logit(p)
            elif name == "siren":
                self.layers = nn.ModuleList([nn.Linear(2, 48, dtype=torch.float64),
                                             nn.Linear(48, 48, dtype=torch.float64),
                                             nn.Linear(48, 48, dtype=torch.float64)])
                with torch.no_grad():
                    for index, layer in enumerate(self.layers):
                        width = layer.in_features
                        lim = 1/width if index == 0 else (6/width)**.5/16.
                        layer.weight.uniform_(-lim, lim)
                        layer.bias.uniform_(-lim, lim)
                self.output = nn.Linear(48, 1, dtype=torch.float64)
                nn.init.zeros_(self.output.weight)
                nn.init.constant_(self.output.bias, self.start_logit)
            elif name == "pixel":
                self.pixels = nn.Parameter(torch.full((n*n,), self.initial, dtype=torch.float64))
            else:
                raise ValueError(name)

    def evaluate(self, points, band=1., sharpness=10., encoded=None):
        if self.name == "pixel":
            return self.pixels.clamp(0, self.upper)
        if self.name == "siren":
            features = points
            for index, layer in enumerate(self.layers):
                omega = (18. + 14.*band) if index == 0 else 16.
                features = torch.sin(omega * layer(features))
        else:
            passed = 1 + 7*band
            gate = (1+passed - self.freq.abs().amax(1)).clamp(0., 1.)
            if encoded is None:
                phase = 2*pi * (points @ self.freq.T)
                encoded = (torch.cos(phase), torch.sin(phase))
            features = torch.cat((gate*encoded[0], gate*encoded[1]), dim=1)
            if self.name != "fourier":
                features = self.trunk(torch.cat((points, features), dim=1))
        raw = self.output(features)
        if self.name == "levelset":
            return self.upper * torch.sigmoid(sharpness*raw[:, 0]) * torch.sigmoid(raw[:, 1])
        return self.upper * torch.sigmoid(raw[:, 0])

    def forward(self, points, band=1., sharpness=10., encoded=None):
        return self.evaluate(points, band, sharpness, encoded)


@dataclass
class Sampling:
    n: int
    coordinates: torch.Tensor
    weights: torch.Tensor
    frequencies: torch.Tensor

    @classmethod
    def build(cls, n, q, device="cpu"):
        axis = (np.arange(n)+.5)/n - .5
        xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        u, w = np.polynomial.legendre.leggauss(q)
        sub = np.stack(np.meshgrid(u, u, indexing="ij"), axis=-1).reshape(-1, 2)/(2*n)
        xy = torch.as_tensor((xy[:, None, :] + sub[None, :, :]).reshape(-1, 2))
        weights = torch.from_numpy(np.outer(w, w).reshape(-1)/4)
        frequencies = torch.fft.fftfreq(n, d=1/n, dtype=torch.float64).abs()
        return cls(n, xy.to(device), weights.to(device), frequencies.to(device))

    def integrate(self, values, cutoff=None):
        image = values.reshape(self.n**2, -1) @ self.weights
        if cutoff is None:
            return image
        taper = (1 - self.frequencies/(cutoff+1)).clamp_min(0)
        tapered = torch.fft.fft2(image.reshape(self.n, self.n)) * (taper[:, None]*taper)
        return torch.fft.ifft2(tapered).real.reshape(-1)


class ParameterMap:
    def __init__(self, field, sampling, *, fixed_trunk=False, cache_encoding=False):
        self.field, self.sampling = field, sampling
        self.fixed_trunk = fixed_trunk
        self.encoded = None
        if cache_encoding and hasattr(field, "freq"):
            phase = 2*pi * (sampling.coordinates @ field.freq.T)
            self.encoded = (torch.cos(phase), torch.sin(phase))
        parts = [(name, value) for name, value in field.named_parameters()
                 if not fixed_trunk or name.startswith("output.")]
        self.spec = [(name, value.shape, value.numel()) for name, value in parts]
        self.initial = torch.cat([value.detach().reshape(-1) for _, value in parts])

    def material(self, vector, phase):
        pieces = vector.split([count for _, _, count in self.spec])
        named = {name: piece.reshape(shape) for (name, shape, _), piece in zip(self.spec, pieces)}
        band, sharpness, cutoff = phase
        samples = functional_call(self.field, named, (self.sampling.coordinates, band, sharpness, self.encoded))
        if self.field.name == "pixel":
            return samples
        return self.sampling.integrate(samples, cutoff)

    def render(self, vector, phase, n):
        if self.field.name == "pixel":
            side = self.sampling.n
            if n % side:
                raise ValueError("Use an integer subdivision for a pixel image")
            y = vector.detach().clamp(0, self.field.upper).numpy().reshape(side, side)
            return np.repeat(np.repeat(y, n//side, axis=0), n//side, axis=1)
        display = ParameterMap(self.field, Sampling.build(n, 1), fixed_trunk=self.fixed_trunk)
        return display.material(vector.detach(), phase).detach().numpy().reshape(n, n)
