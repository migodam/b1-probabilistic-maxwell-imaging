"""Independent radial transmission checks for continuum topological and shape limits."""
import json
from pathlib import Path

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp, spherical_jn, spherical_yn, yv, yvp


def solution_values(k, r, family):
    value, derivative = {"J": (jv, jvp), "Y": (yv, yvp), "H": (hankel1, h1vp)}[family]
    return complex(value(0, k*r)), complex(k*derivative(0, k*r))


def homogeneous_disk(kout, khost, radius):
    jo, jh, ho = [solution_values(k, radius, family)
                  for k, family in ((kout, "J"), (khost, "J"), (kout, "H"))]
    return np.linalg.solve(np.column_stack((jh, -np.array(ho))), jo)


def nested_disk(kout, khost, kin, radius, small):
    jc, ji, yi = [solution_values(k, small, family)
                  for k, family in ((kin, "J"), (khost, "J"), (khost, "Y"))]
    jo, jh, yh, ho = [solution_values(k, radius, family)
                      for k, family in ((kout, "J"), (khost, "J"), (khost, "Y"), (kout, "H"))]
    mat = np.zeros((4,4), dtype=complex)
    mat[:2,:3] = np.column_stack((jc, -np.array(ji), -np.array(yi)))
    mat[2:,1:] = np.column_stack((jh, yh, -np.array(ho)))
    return np.linalg.solve(mat, (0, 0, *jo))[-1]


def verify_circular_transmission():
    k0, radius, receiver = 2*np.pi, .39, .79
    eps_out, eps_host = 1., 3.7
    kout, khost = k0*np.sqrt([eps_out, eps_host])
    core, scattered = homogeneous_disk(kout, khost, radius)
    jh, hh, ho = [solution_values(k, radius, family)
                  for k, family in ((khost, "J"), (khost, "H"), (kout, "H"))]
    matrix = np.column_stack((jh, -np.array(ho)))
    _, green_amp = np.linalg.solve(matrix, -.25j*np.asarray(hh))
    _, ring_amp = np.linalg.solve(matrix, (0, 1))
    outgoing = hankel1(0, kout*receiver)
    rows = {}
    for eps_inside in (1., 6.2):
        target = k0*k0*(eps_inside-eps_host)*core*green_amp*outgoing
        errors = []
        for fraction in (.16, .08, .04, .02, .01, .005):
            rho = fraction*radius
            actual = (nested_disk(kout, khost, k0*np.sqrt(eps_inside), radius, rho)-scattered)
            actual *= outgoing / (np.pi*rho*rho)
            errors.append(dict(radius_over_host=fraction, relative_error=float(abs(actual-target)/abs(target))))
        assert errors[-1]["relative_error"] < .006
        rows[f"nucleation_epsilon_{eps_inside}"] = errors
    target = k0*k0*(eps_host-eps_out)*core*jh[0]*ring_amp*outgoing
    errors = []
    for fraction in (.04, .02, .01, .005, .0025, .00125):
        shift = fraction*radius
        right = homogeneous_disk(kout, khost, radius+shift)[1]
        left = homogeneous_disk(kout, khost, radius-shift)[1]
        value = (right-left)*outgoing/(2*shift)
        errors.append(dict(step_over_host=fraction, relative_error=float(abs(value-target)/abs(target))))
    assert errors[-1]["relative_error"] < .001
    rows["existing_boundary_derivative"] = errors
    return rows


def verify_vector_dipole():
    def riccati(z, outgoing=False):
        y, dy = spherical_jn(1,z), spherical_jn(1,z,derivative=True)
        if outgoing:
            y += 1j*spherical_yn(1,z)
            dy += 1j*spherical_yn(1,z,derivative=True)
        return z*y, y+z*dy

    rows = {}
    for contrast_ratio in (.34, 2.7):
        m = np.sqrt(contrast_ratio)
        table = []
        for x in (.25, .125, .0625, .03125, .015625):
            u, du = riccati(x)
            v, dv = riccati(m*x)
            h, dh = riccati(x, outgoing=True)
            exact = (m*v*du-u*dv)/(m*v*dh-h*dv)
            topological = -2j/3*(contrast_ratio-1)/(contrast_ratio+2)*x**3
            table.append(dict(size=x, relative_error=float(abs(exact-topological)/abs(exact))))
        assert table[-1]["relative_error"] < .001
        rows[f"permittivity_ratio_{contrast_ratio}"] = table
    return rows


if __name__ == "__main__":
    import sys

    result = dict(tm_radial_nonuniform=verify_circular_transmission(),
                  vector_homogeneous_mie_dipole=verify_vector_dipole())
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n")
    for study, branches in result.items():
        for name, records in branches.items():
            print(study, name, records[-1])
