"""Reflection ambiguity for an axis-symmetric acquisition, with independent ports."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve
from scipy.special import hankel1, jv


def main(output):
    side, electrical = 25, 2.7
    axis = (np.arange(side) + .5) / side - .5
    xx, yy = np.meshgrid(axis, axis)
    cells = np.column_stack((xx.ravel(), yy.ravel()))
    k, radius = 2*np.pi*electrical, 1/(side*np.sqrt(np.pi))
    distance = np.linalg.norm(cells[:, None] - cells[None, :], axis=-1)
    constant = .5j*np.pi*k*radius*jv(1,k*radius)
    green = constant*hankel1(0,k*np.where(distance == 0, radius, distance))
    np.fill_diagonal(green, .5j*np.pi*k*radius*hankel1(1,k*radius)-1)
    base = np.where(np.linalg.norm(cells, axis=-1) <= .42, 2.4, 0.)
    upper = ((cells[:,0]-.06)**2+(cells[:,1]-.18)**2) < .095**2
    lower = ((cells[:,0]-.06)**2+(cells[:,1]+.18)**2) < .095**2
    true, wrong = base.copy(), base.copy()
    true[upper], wrong[lower] = 0., 0.
    tx = np.exp(1j*k*cells[:,0,None]*np.array([1., -1.])[None,:])
    ports = np.asarray([[-2,0], [-1.35,0], [1.35,0], [2,0],
                        [1.45,.4], [.6,-1.38], [-1.5,-.8]])
    recv = constant*hankel1(0,k*np.linalg.norm(ports[:,None]-cells[None,:],axis=2))

    def predict(material):
        block = np.flatnonzero(material)
        matrix = np.eye(len(block)) - material[block,None] * green[np.ix_(block,block)]
        current = solve(matrix, material[block,None]*tx[block], check_finite=False)
        check = float(np.linalg.norm(matrix @ current-material[block,None]*tx[block]) /
                      np.linalg.norm(material[block,None]*tx[block]))
        return recv[:,block] @ current, check

    seed, r0 = predict(base)
    observed, r1 = predict(true)
    mirrored, r2 = predict(wrong)
    err = lambda a, b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
    seed_fit = err(seed[:4], observed[:4])
    wrong_fit = err(mirrored[:4], observed[:4])
    holdout = err(mirrored[4:], observed[4:])
    l2_ratio = float(np.linalg.norm(wrong-true)/np.linalg.norm(base-true))
    assert wrong_fit < 1.e-12 and seed_fit > 1.e-2 and holdout > 1.e-2
    assert abs(l2_ratio - np.sqrt(2)) < 1.e-14
    result = dict(shape=[side,side], electrical=electrical, hole_pixels=int(upper.sum()),
                  training_ports=len(ports[:4])*tx.shape[1], holdout_ports=len(ports[4:])*tx.shape[1],
                  original_max_residual=max(r0,r1,r2), seed_train=seed_fit,
                  wrong_hole_train=wrong_fit, wrong_hole_off_axis=holdout,
                  material_l2_increase_factor=l2_ratio)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
