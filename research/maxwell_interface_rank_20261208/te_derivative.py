"""Fixed open development TE directional derivative check."""
from time import perf_counter

import numpy as np

from te_setup import BASE_GROUP
from te_front import Exterior, Geometry

x = np.array([-.19, .07, .25, .14, .31, 3.9, .29, -.14, .26, .032, -.59, 4.6])
dx = np.array([.1, -.2, .1, .03, .05, -.3, -.07, .08, .03, .04, -.09, .17])
E = Exterior(BASE_GROUP)
for fitted in (False, True):
    start = perf_counter()
    geom = Geometry(x, True)
    y, jacobian = E.assemble(geom, x, fitted, True)
    print("fitted", fitted, "jac_time", perf_counter()-start, "coverage",
          abs(geom.coverage.sum(axis=1)-1).max(), "signal", np.linalg.norm(y),
          "counts", E.counter, flush=True)
    tangent = jacobian @ dx
    for e in (1e-4, 3e-5, 1e-5):
        yp = E.assemble(Geometry(x+e*dx, False), x+e*dx, fitted, False)[0]
        ym = E.assemble(Geometry(x-e*dx, False), x-e*dx, fitted, False)[0]
        print(e, np.linalg.norm((yp-ym)/(2*e)-tangent)/np.linalg.norm(tangent), flush=True)
