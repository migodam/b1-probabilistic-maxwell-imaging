"""An optional Metal correction solver. Callers verify the original FP64 equations."""

import os

import numpy as np

from pec_vie import IMAGE


class MetalKernel:
    def __init__(self, original):
        import mlx.core as mx

        # Keep released work buffers from competing with other reference solves.
        mx.set_cache_limit(int(os.environ.get("PM_MAXWELL_METAL_CACHE_MIB", "384")) * 2**20)
        self.mx = mx
        self.n = original.n
        self.shape = original.fft_shape
        self.direct = mx.array(original.direct.astype(np.complex64))
        self.image = mx.array(original.image.astype(np.complex64))
        bins = np.arange(self.shape[-1])
        self.reverse = mx.array((-bins) % len(bins), dtype=mx.int32)
        self.phase = mx.array(np.exp(-2j * np.pi * bins * (self.n - 1) / len(bins)).astype(np.complex64))
        self.image_parity = mx.array(IMAGE.astype(np.float32)).reshape(1, 3, 1, 1, 1)
        mx.eval(self.direct, self.image, self.reverse, self.phase)

    def multiply(self, field, spectrum):
        mx = self.mx
        x, y, z = (field[:, i] for i in range(3))
        xx, yy, zz, xy, xz, yz = (spectrum[i] for i in range(6))
        return mx.stack([xx*x + xy*y + xz*z, xy*x + yy*y + yz*z, xz*x + yz*y + zz*z], axis=1)

    def propagation(self, current):
        mx, n = self.mx, self.n
        source = mx.moveaxis(current.reshape(-1, n, n, n, 3), -1, 1)
        axes = (-3, -2, -1)
        transformed = mx.fft.fftn(source, s=self.shape, axes=axes)
        reflected = mx.take(transformed, self.reverse, axis=-1) * self.phase * self.image_parity
        out = self.multiply(transformed, self.direct) + self.multiply(reflected, self.image)
        physical = mx.fft.ifftn(out, axes=axes)[:, :, :n, :n, :n]
        return mx.moveaxis(physical, 1, -1).reshape(len(current), -1, 3)

    def correction(self, contrast, preconditioner, residual, *, tolerance=4e-5, maxiter=65):
        mx = self.mx
        x = mx.array(np.asarray(contrast, dtype=np.complex64))
        inv = mx.array(np.asarray(preconditioner, dtype=np.complex64))
        r = mx.array(np.asarray(residual, dtype=np.complex64))

        def block(matrix, fields):
            return (matrix[None] @ fields[..., None])[..., 0]

        def apply(fields):
            value = fields - self.propagation(block(x, fields))
            return block(inv, value)

        def dot(p, q):
            return mx.sum(mx.conjugate(p)*q, axis=(1, 2), keepdims=True)

        def divide(a, b, active):
            return mx.where(active, a / mx.where(active, b, 1), 0)

        r = block(inv, r)
        shadow = r
        base = mx.maximum(mx.real(dot(r,r)), 1e-31)
        result = mx.zeros_like(r)
        direction, image = mx.zeros_like(r), mx.zeros_like(r)
        alpha, omega, previous = (mx.ones((len(r), 1, 1), dtype=mx.complex64) for _ in range(3))
        active = mx.real(dot(r, r)) > base * tolerance**2
        mx.eval(result, r, base, active)
        for step in range(1, maxiter+1):
            rho = dot(shadow, r)
            active = active & (mx.abs(rho) > 1e-30) & (mx.abs(omega) > 1e-25)
            beta = divide(rho*alpha, previous*omega, active)
            direction = mx.where(active, r + beta * (direction - omega * image), 0)
            image = apply(direction)
            denominator = dot(shadow, image)
            active = active & (mx.abs(denominator) > 1e-30)
            alpha = divide(rho, denominator, active)
            inter = r - alpha * image
            result = result + alpha * direction
            remaining = active & (mx.real(dot(inter, inter)) > base * tolerance**2)
            v = apply(mx.where(remaining, inter, 0))
            divisor = mx.real(dot(v, v))
            viable = remaining & (divisor > 1e-30)
            omega = divide(dot(v, inter), divisor, viable)
            result = result + omega * inter
            r = inter - omega * v
            previous = mx.where(active, rho, 1)
            active = viable & (mx.real(dot(r,r)) > base * tolerance**2)
            mx.eval(r, active, result, direction, image, rho, alpha, omega, previous)
            if not bool(mx.any(active).item()):
                break
        return np.asarray(result, dtype=np.complex128), step
