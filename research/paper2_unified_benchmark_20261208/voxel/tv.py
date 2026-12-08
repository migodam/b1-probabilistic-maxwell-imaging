"""Grid-scaled smoothed total variation and its lagged-diffusivity majorizer."""


class SmoothedTV:
    def __init__(self, xp, n, weight=3e-4, delta=.2, ridge=5e-5):
        if n <= 1 or weight < 0 or delta <= 0 or ridge < 0:
            raise ValueError("Invalid TV grid or regularization")
        self.xp, self.n, self.delta = xp, n, delta
        self.weight, self.ridge = weight / n**3, ridge / n**3
        pairs = []
        for axis in (1, 2, 3):
            lower = [slice(None)] * 4
            upper = lower.copy()
            lower[axis], upper[axis] = slice(None, -1), slice(1, None)
            pairs.append((tuple(lower), tuple(upper)))
        self.pairs = tuple(pairs)

    def energy(self, material):
        xp = self.xp
        result = self.ridge / 2 * xp.sum(material**2)
        for lo, hi in self.pairs:
            derivative = self.n * (material[hi] - material[lo])
            denominator = xp.hypot(derivative, self.delta) + self.delta
            result += self.weight * xp.sum(derivative**2 / denominator)
        return float(result)

    def linearize(self, material):
        scale = self.weight * self.n**2
        weights = tuple(scale / self.xp.hypot(self.n * (material[hi] - material[lo]), self.delta)
                        for lo, hi in self.pairs)

        def majorizing_normal(direction):
            out = self.ridge * direction
            for (lo, hi), weight in zip(self.pairs, weights, strict=True):
                flux = weight * (direction[hi] - direction[lo])
                out[lo] -= flux
                out[hi] += flux
            return out

        return majorizing_normal(material), majorizing_normal
