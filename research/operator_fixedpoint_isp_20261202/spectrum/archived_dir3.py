"""Audit the exact saved DIR3 signed-lag kernel, including both material contracts."""
import hashlib

import numpy as np
from scipy.fft import fft2

from audit import HERE, ROOT, PhysicalGreen, spectra, write_json


SOURCE = ROOT/".artifacts/breakthrough_20261202/dir3_sampling_routed_ap/data/online"
NAME = "tm01__d2p5__a360__n10"
PARENT = ROOT/".artifacts/tm_information_boundary_20261202/online"/f"{NAME}.npz"


def main():
    paths = [SOURCE/f"{NAME}{suffix}.npz" for suffix in ("", "__dir3_lossless")]
    with np.load(paths[0]) as archived, np.load(paths[1]) as lossless:
        n = int(archived["shape"][0])
        k = float(archived["k0"])
        width = float(n*np.ptp(archived["centers"][:, 0])/(n-1))
        shifts = np.arange(1-n, n)
        pad = int(archived["kernel0"].shape[0])
        exact_width = width
        parent_quadrature = None
        if PARENT.is_file():
            with np.load(PARENT) as source:
                exact_width = float(source["width"])
                parent_quadrature = str(source["inverse_quadrature"])
        g = PhysicalGreen("tm_deconvolved", n, exact_width, k, receiver_order=4)
        exact = archived["kernel0"][np.ix_(shifts % pad, shifts % pad)]
        regeneration_delta = float(np.max(abs(exact - g.kernel)))
        g.kernel = exact
        g.native.spectrum = fft2(archived["kernel0"], workers=1)
        sha256 = []
        for path in paths:
            with path.open("rb") as file:
                sha256.append(hashlib.file_digest(file, "sha256").hexdigest())
        result, arrays = spectra(g, 1., validate=True)
        result.update(n=n, width=exact_width, k=k, electrical_width=exact_width*k/(2*np.pi),
                      archive_relative_paths=[str(p.relative_to(ROOT)) for p in paths],
                      archive_sha256=sha256,
                      archive_fixed_loss=[float(a["loss"]) for a in (archived, lossless)],
                      both_archive_kernels_identical=bool(np.array_equal(archived["kernel0"], lossless["kernel0"])),
                      regenerated_kernel_max_abs_defect=regeneration_delta,
                      inverse_quadrature=parent_quadrature)
    np.savez_compressed(HERE/f"{NAME}__archived_spectrum.npz", **arrays)
    write_json(HERE/f"{NAME}__archived_spectrum.json", result)


if __name__ == "__main__":
    main()
