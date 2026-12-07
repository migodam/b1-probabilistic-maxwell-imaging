"""Continuous real-harmonic shape and independent nested-wall Port–Maxwell chart."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit, sph_harm_y

PREVIOUS = Path(__file__).resolve().parent.parent / "maxwell_interface_rank_20261208"
if str(PREVIOUS) not in sys.path:
    sys.path.insert(0, str(PREVIOUS))

from trace_maxwell import Surface, Transmission, harmonics, trace_grid
from vector_data import K, polar_modes, port_map
from chart_fast import BatchedTransmission


@dataclass(frozen=True)
class ChartConfig:
    """A finite angular chart and a separate Maxwell trace truncation."""

    outer_degree: int = 2
    thickness_degree: int = 0
    shell: bool = False
    wall: str = "ratio"
    trace_degree: int = 5
    rule: int | None = None
    outer_modes: tuple | None = None
    thickness_modes: tuple | None = None
    cavity: tuple | None = None
    fraction_bounds: tuple = (.32, .95)
    radius_bounds: tuple = (.085, .24)

    def __post_init__(self):
        if self.wall not in ("ratio", "radial", "logratio"):
            raise ValueError("The wall chart is ratio, radial, or logratio")
        if self.trace_degree < 1 or self.outer_degree > 6 or self.thickness_degree > 4:
            raise ValueError("This chart uses at most degree-6 shape and degree-4 wall bands")
        if self.rule is not None and self.rule < self.trace_degree + 1:
            raise ValueError("The angular rule must resolve the Maxwell trace basis")
        for kind, minimum, maximum in (("outer_modes", 2, 6), ("thickness_modes", 1, 4)):
            value = getattr(self, kind)
            if value is None:
                continue
            ids = tuple(tuple(int(j) for j in pair) for pair in value)
            if len(set(ids)) != len(ids) or any(not minimum <= l <= maximum or abs(m) > l for l, m in ids):
                raise ValueError(f"Invalid real harmonic list for {kind}")
            object.__setattr__(self, kind, ids)
        a, b = self.fraction_bounds
        if not 0 < a < b < 1:
            raise ValueError("Strictly interior wall fractions are required")
        if not 0 < self.radius_bounds[0] < self.radius_bounds[1]:
            raise ValueError("Radius bounds must be positive and sorted")
        if self.cavity is not None:
            er, ei = self.cavity
            if er <= 0 or ei < 0:
                raise ValueError("Cavity material must be passive and positive-real")
            object.__setattr__(self, "cavity", (float(er), float(ei)))
        object.__setattr__(self, "fraction_bounds", tuple(self.fraction_bounds))
        object.__setattr__(self, "radius_bounds", tuple(self.radius_bounds))


@dataclass(frozen=True)
class Layout:
    outer: slice
    wall0: int | None
    inner: slice | None
    cavity: slice | None
    size: int


def mode_ids(cfg, kind="outer"):
    """Return the real (ell,m) identities in their exact parameter order."""
    if kind == "outer":
        return cfg.outer_modes if cfg.outer_modes is not None else tuple(
            (l, m) for l in range(2, cfg.outer_degree+1) for m in range(-l, l+1))
    if kind in ("inner", "wall", "thickness"):
        return cfg.thickness_modes if cfg.thickness_modes is not None else tuple(
            (l, m) for l in range(1, cfg.thickness_degree+1) for m in range(-l, l+1))
    raise ValueError("The harmonic list is outer or thickness")


@lru_cache(maxsize=32)
def layout(cfg):
    end = 6 + len(mode_ids(cfg, "outer"))
    if not cfg.shell:
        return Layout(slice(6, end), None, None, None, end)
    end_wall = end+1+len(mode_ids(cfg, "inner"))
    cavity = slice(end_wall,end_wall+2) if cfg.cavity is None else None
    return Layout(slice(6,end), end, slice(end+1,end_wall), cavity,
                  end_wall if cavity is None else end_wall+2)


def bounds(cfg):
    """Analytic nesting is guaranteed throughout the returned rectangular box."""
    lay = layout(cfg)
    low = np.empty(lay.size)
    high = np.empty(lay.size)
    low[:6] = [-.115,-.115,-.115,np.log(cfg.radius_bounds[0]),1.01,0.]
    high[:6] = [.115,.115,.115,np.log(cfg.radius_bounds[1]),13.5,.85]
    band = {2:.44,3:.28,4:.23,5:.18,6:.16}
    high[lay.outer] = [band[l]/np.sqrt(2*l+1) for l,m in mode_ids(cfg)]
    low[lay.outer] = -high[lay.outer]
    if cfg.shell:
        low[lay.wall0], high[lay.wall0] = -6, 6
        if cfg.wall == "logratio":
            span = np.log(cfg.fraction_bounds[1]/cfg.fraction_bounds[0])
            band = {1:.115,2:.085,3:.055,4:.045}
            high[lay.inner] = [span*band[l]/np.sqrt(2*l+1) for l,m in mode_ids(cfg,"inner")]
        else:
            high[lay.inner] = [1.20/np.sqrt(2*l+1) for l,m in mode_ids(cfg,"inner")]
        low[lay.inner] = -high[lay.inner]
        if lay.cavity is not None:
            low[lay.cavity] = [1.,0.]
            high[lay.cavity] = [13.5,.85]
    return low,high


def seed(cfg, six, fraction=.78, cavity=(1.16,.025)):
    """Embed [centre, radius, real permittivity, loss] in the chosen chart."""
    lay = layout(cfg)
    result = np.zeros(lay.size)
    result[:6] = np.asarray(six)
    if result[3] <= 0:
        raise ValueError("The initial physical radius must be positive")
    result[3] = np.log(result[3])
    if cfg.shell:
        low, high = cfg.fraction_bounds
        v = (fraction-low)/(high-low)
        if not 0 < v < 1:
            raise ValueError("The initial wall fraction must be interior")
        if cfg.wall == "logratio":
            result[lay.wall0], _, _ = logratio_parameters(result[lay.inner], np.log(fraction), cfg)
        else:
            result[lay.wall0] = np.log(v/(1-v))
        if lay.cavity is not None:
            result[lay.cavity] = cavity
    return result


def embed(x, old, new, fraction=.78):
    """Exact extension by zero modes when the material and wall conventions agree."""
    x = _check_x(x,old)
    old_layout, new_layout = layout(old), layout(new)
    six = x[:6].copy()
    six[3] = np.exp(six[3])
    result = seed(new, six, fraction=fraction)
    for i, ident in enumerate(mode_ids(old)):
        keys = mode_ids(new)
        if ident not in keys:
            raise ValueError("Target chart drops an outer mode")
        result[new_layout.outer.start+keys.index(ident)] = x[old_layout.outer.start+i]
    if old.shell and new.shell:
        if old.wall != new.wall or old.fraction_bounds != new.fraction_bounds:
            raise ValueError("Different wall conventions require a physical rechart")
        result[new_layout.wall0] = x[old_layout.wall0]
        for i,ident in enumerate(mode_ids(old,"inner")):
            keys = mode_ids(new,"inner")
            if ident not in keys:
                raise ValueError("Target chart drops a wall mode")
            result[new_layout.inner.start+keys.index(ident)] = x[old_layout.inner.start+i]
        if new_layout.cavity is not None:
            result[new_layout.cavity] = old.cavity if old_layout.cavity is None else x[old_layout.cavity]
        elif old_layout.cavity is not None and not np.array_equal(x[old_layout.cavity],new.cavity):
            raise ValueError("Fixing a different cavity permittivity changes the model")
        elif old_layout.cavity is None and old.cavity != new.cavity:
            raise ValueError("Fixing a different cavity permittivity changes the model")
    elif old.shell:
        raise ValueError("Target chart drops an active interface")
    return result


def _check_x(x,cfg):
    x = np.asarray(x,dtype=float)
    if x.ndim != 1 or len(x) != layout(cfg).size or not np.isfinite(x).all():
        raise ValueError("Parameter length or value does not belong to this chart")
    if x[4] <= 0 or x[5] < 0:
        raise ValueError("The body material must be passive and positive-real")
    lay = layout(cfg)
    if lay.cavity is not None and (x[lay.cavity.start] <= 0 or x[lay.cavity.start+1] < 0):
        raise ValueError("The cavity material must be passive and positive-real")
    return x


def real_harmonics(directions, ids):
    """Use real harmonics with the per-degree addition-theorem norm equal to one."""
    q = len(directions)
    if not ids:
        return np.empty((q,0)),np.empty((q,2,0))
    basis = harmonics(directions,max(l for l,m in ids))
    columns = np.array([l*l+l+abs(m)-1 for l,m in ids])
    scales = np.array([np.sqrt(4*np.pi/(2*l+1)) if m==0 else
                       (-1)**abs(m)*np.sqrt(8*np.pi/(2*l+1)) for l,m in ids])
    value = basis.y[:,columns]
    gradient = basis.a[:,:,columns] * np.sqrt(basis.ell[columns]*(basis.ell[columns]+1))
    negative = np.array([m<0 for l,m in ids])
    return np.where(negative,value.imag,value.real)*scales, np.where(
        negative,gradient.imag,gradient.real)*scales


def _value_harmonics(directions,ids):
    if not ids:
        return np.empty((len(directions),0))
    ell,m = np.asarray(ids).T
    theta = np.arctan2(np.linalg.norm(directions[:,:2],axis=1),directions[:,2])
    phi = np.arctan2(directions[:,1],directions[:,0])
    value = sph_harm_y(ell[None],abs(m)[None],theta[:,None],phi[:,None])
    scale = np.sqrt(4*np.pi/(2*ell+1))*np.where(m==0,1,np.sqrt(2)*(-1)**abs(m))
    return np.where(m<0,value.imag,value.real)*scale


@lru_cache(maxsize=72)
def _grid_basis(cfg):
    grid = trace_grid(cfg.trace_degree,cfg.rule)
    out = real_harmonics(grid.basis.direction,mode_ids(cfg))
    inside = real_harmonics(grid.basis.direction,mode_ids(cfg,"inner")) if cfg.shell else None
    return grid,out,inside


def _cap_radius(x,cfg,jac):
    """Smooth lower bound of the outer radius from the addition theorem."""
    lay = layout(cfg)
    degree = np.array([l for l,m in mode_ids(cfg)],dtype=int)
    coeff = x[lay.outer]
    penalty = 0.
    slope = np.zeros_like(coeff)
    # Include the same five possible bands even when some are disabled. Thus
    # adding a zero-amplitude band leaves a constant radial wall unchanged.
    for l in range(2,7):
        take = degree==l
        norm = np.sqrt(1e-4 + coeff[take]@coeff[take])
        penalty += norm
        slope[take] = coeff[take]/norm
    cap = np.exp(x[3]-penalty)
    if not jac:
        return cap,None
    gradient = np.zeros(lay.size)
    gradient[3] = cap
    gradient[lay.outer] = -cap*slope
    return cap,gradient


def _logratio_band_norm(coefficients,cfg):
    low,high = np.log(cfg.fraction_bounds)
    ell = np.asarray([l for l,m in mode_ids(cfg,"inner")],dtype=int)
    margin = .001*(high-low)
    total = 0.
    gradient = np.zeros_like(coefficients)
    for l in range(1,5):
        active = ell==l
        band = coefficients[active]
        norm = np.sqrt(margin*margin+band@band)
        total += norm
        gradient[active] = band/norm
    return low,high,total,gradient


def _logratio_constant(wall0,coefficients,cfg):
    low,high,spread,dspread = _logratio_band_norm(coefficients,cfg)
    width = high-low-2*spread
    if width <= 0:
        raise ValueError("The wall amplitudes exceed the certified log-ratio spread")
    p = expit(wall0)
    return low+spread+width*p, width*p*(1-p), (1-2*p)*dspread, spread


def logratio_parameters(coefficients,mean_log_ratio,cfg):
    """Put actual log-ratio coefficients in the certified latent box."""
    if not cfg.shell or cfg.wall != "logratio":
        raise ValueError("Log-ratio parameters require a logratio shell")
    lay = layout(cfg)
    low,high = bounds(cfg)
    coefficients = np.asarray(coefficients,dtype=float)
    if coefficients.shape != low[lay.inner].shape:
        raise ValueError("Wrong number of independent wall modes")
    safe = np.clip(coefficients,low[lay.inner],high[lay.inner])
    a,b,spread,_ = _logratio_band_norm(safe,cfg)
    fraction = (mean_log_ratio-a-spread)/(b-a-2*spread)
    p = np.clip(fraction,expit(low[lay.wall0]),expit(high[lay.wall0]))
    latent = np.log(p/(1-p))
    mu,_,_,_ = _logratio_constant(latent,safe,cfg)
    return latent,safe,dict(log_mean_before=float(mean_log_ratio),log_mean_after=float(mu),
                           clipped_coefficients=int(np.count_nonzero(coefficients!=safe)),
                           clipped_mean=bool(p!=fraction))


def wall_gap_bound(x,cfg):
    """Certified lower bound for r_outer-r_inner on the entire sphere."""
    if not cfg.shell:
        raise ValueError("There is no wall in a solid chart")
    x = _check_x(x,cfg)
    cap,_ = _cap_radius(x,cfg,False)
    upper = cfg.fraction_bounds[1]
    if cfg.wall == "logratio":
        lay = layout(cfg)
        mu,_,_,spread = _logratio_constant(x[lay.wall0],x[lay.inner],cfg)
        upper = np.exp(mu+spread)
    return float(cap*(1-upper))


def rechart(x,old,new):
    """Map a legal wall geometry to logratio using only its two radial functions."""
    if not old.shell or not new.shell or new.wall != "logratio":
        raise ValueError("A multi-wall source and logratio target are required")
    x = _check_x(x,old)
    a,b = layout(old),layout(new)
    grid = trace_grid(1,23)
    rays = grid.basis.direction
    weight = grid.weight/np.sum(grid.weight)
    sw = np.sqrt(weight)
    original,epsilon,_ = surfaces_at(x,old,rays)
    out = _value_harmonics(rays,mode_ids(new))
    inside = _value_harmonics(rays,mode_ids(new,"inner"))
    result = np.zeros(b.size)
    result[:6] = x[:6]
    if set(mode_ids(old)).issubset(mode_ids(new)):
        ids = mode_ids(new)
        for ident,value in zip(mode_ids(old),x[a.outer]):
            result[b.outer.start+ids.index(ident)] = value
    else:
        fit = np.column_stack((np.ones(len(rays)),out))
        extension = np.linalg.lstsq(sw[:,None]*fit,sw*np.log(original[0].r),rcond=None)[0]
        result[3],result[b.outer] = extension[0],extension[1:]
    if b.cavity is not None:
        result[b.cavity] = [epsilon[1].real,epsilon[1].imag]
    lower,upper = bounds(new)
    outer_clips = int(np.count_nonzero(np.clip(result,lower,upper)[:b.wall0] != result[:b.wall0]))
    result = np.clip(result,lower,upper)
    target_log = np.log(original[1].r)-result[3]-out@result[b.outer]
    fit = np.column_stack((np.ones(len(rays)),inside))
    extension = np.linalg.lstsq(sw[:,None]*fit,sw*target_log,rcond=None)[0]
    _,coeff,_ = logratio_parameters(extension[1:],extension[0],new)
    mean = weight@(target_log-inside@coeff)
    result[b.wall0],result[b.inner],note = logratio_parameters(extension[1:],mean,new)
    adjusted,eps_adjusted,_ = surfaces_at(result,new,rays)
    difference = np.stack([n.r-o.r for n,o in zip(adjusted,original)])
    return result,dict(**note,outer_clips=outer_clips,cavity_changed=eps_adjusted[1]!=epsilon[1],
                       radial_rms=np.sqrt(difference**2@weight).tolist(),
                       radial_max=np.max(abs(difference),axis=1).tolist(),
                       minimum_wall_gap_bound=wall_gap_bound(result,new),quadrature_points=len(rays))


def _geometry(x,cfg,out,inside,jac):
    lay = layout(cfg)
    y,gy = out
    nr = len(y)
    r = np.exp(x[3]+y @ x[lay.outer])
    s = gy @ x[lay.outer]
    surfaces = [Surface(r,s)]
    epsilon = [complex(x[4],x[5])]
    derivatives = []
    if jac:
        dr = np.zeros((nr,lay.size))
        ds = np.zeros((nr,2,lay.size))
        dr[:,3]=r
        dr[:,lay.outer] = r[:,None]*y
        ds[:,:,lay.outer] = gy
        derivatives.append((dr,ds))
    if not cfg.shell:
        return surfaces,epsilon,derivatives
    h,gh = inside
    b = x[lay.inner]
    if cfg.wall == "logratio":
        mu,d0,db,_ = _logratio_constant(x[lay.wall0],b,cfg)
        fraction = np.exp(mu+h@b)
        ri = r*fraction
        si = s+gh@b
        surfaces.append(Surface(ri,si))
        epsilon.append(complex(*x[lay.cavity]) if lay.cavity is not None else complex(*cfg.cavity))
        if jac:
            dri = fraction[:,None]*dr
            dri[:,lay.wall0] = ri*d0
            dri[:,lay.inner] = ri[:,None]*(h+db)
            dsi = ds.copy()
            dsi[:,:,lay.inner] = gh
            derivatives.append((dri,dsi))
        return surfaces,epsilon,derivatives
    eta = x[lay.wall0]+h@b
    dg = gh@b
    p = expit(eta)
    lower,upper = cfg.fraction_bounds
    rho = lower+(upper-lower)*p
    r1 = (upper-lower)*p*(1-p)
    if jac:
        d_eta = np.zeros((nr,lay.size))
        d_eta[:,lay.wall0] = 1
        d_eta[:,lay.inner] = h
        d_g = np.zeros((nr,2,lay.size))
        d_g[:,:,lay.inner] = gh
        r2 = r1*(1-2*p)
    if cfg.wall == "ratio":
        ri = r*rho
        k = r1/rho
        si = s+k[:,None]*dg
        if jac:
            dri = rho[:,None]*dr+(r*r1)[:,None]*d_eta
            dsi = ds+k[:,None,None]*d_g+(r2/rho-k*k)[:,None,None]*dg[:,:,None]*d_eta[:,None,:]
    else:
        cap,d_cap = _cap_radius(x,cfg,jac)
        ri = r-cap*(1-rho)
        numerator = r[:,None]*s+(cap*r1)[:,None]*dg
        si = numerator/ri[:,None]
        if jac:
            dri = dr - (1-rho)[:,None]*d_cap+(cap*r1)[:,None]*d_eta
            dnum = (s[:,:,None]*dr[:,None,:]+r[:,None,None]*ds
                    +r1[:,None,None]*dg[:,:,None]*d_cap
                    +(cap*r2)[:,None,None]*dg[:,:,None]*d_eta[:,None,:] + (cap*r1)[:,None,None]*d_g)
            dsi = (dnum-si[:,:,None]*dri[:,None,:])/ri[:,None,None]
    surfaces.append(Surface(ri,si))
    epsilon.append(complex(*x[lay.cavity]) if lay.cavity is not None else complex(*cfg.cavity))
    if jac:
        derivatives.append((dri,dsi))
    return surfaces,epsilon,derivatives


def surfaces_at(x,cfg,directions=None,jac=False):
    """Return physical radii/slopes and analytic derivatives, with one shared angular frame."""
    x = _check_x(x,cfg)
    if directions is None:
        _,out,inside = _grid_basis(cfg)
    else:
        directions = np.asarray(directions,dtype=float)
        length = np.linalg.norm(directions,axis=1)
        if np.any(length <= 0):
            raise ValueError("Directions must be nonzero")
        directions = directions/length[:,None]
        out = real_harmonics(directions,mode_ids(cfg))
        inside = real_harmonics(directions,mode_ids(cfg,"inner")) if cfg.shell else None
    return _geometry(x,cfg,out,inside,jac)


def material_at(x,cfg,points):
    """Evaluate continuous relative permittivity at Cartesian positions."""
    x = _check_x(x,cfg)
    relative = np.asarray(points)-x[:3]
    radius = np.linalg.norm(relative,axis=1)
    dirs = np.divide(relative,radius[:,None],where=radius[:,None]>0,out=np.zeros_like(relative))
    dirs[radius==0] = [0.,0.,1.]
    material = np.ones(len(relative),dtype=complex)
    lay = layout(cfg)
    outer = mode_ids(cfg)
    inner = mode_ids(cfg,"inner")
    cap = _cap_radius(x,cfg,False)[0] if cfg.shell and cfg.wall=="radial" else None
    for start in range(0,len(relative),8192):
        part = slice(start,start+8192)
        rays = dirs[part]
        ro = np.exp(x[3]+_value_harmonics(rays,outer)@x[lay.outer])
        out = material[part]
        out[radius[part]<=ro] = complex(x[4],x[5])
        if cfg.shell:
            modes = _value_harmonics(rays,inner)@x[lay.inner]
            if cfg.wall == "logratio":
                mu,_,_,_ = _logratio_constant(x[lay.wall0],x[lay.inner],cfg)
                ri = ro*np.exp(mu+modes)
            else:
                eta = x[lay.wall0]+modes
                first,last = cfg.fraction_bounds
                fraction = first+(last-first)*expit(eta)
                ri = ro*fraction if cfg.wall=="ratio" else ro-cap*(1-fraction)
            cavity = cfg.cavity if lay.cavity is None else x[lay.cavity]
            out[radius[part]<=ri] = complex(*cavity)
    return material


@dataclass
class PreparedState:
    """An immutable physical state with a lazy tangent and an incremental receipt."""

    x: np.ndarray
    cfg: ChartConfig
    problem: BatchedTransmission
    wave: np.ndarray
    triangle: tuple
    diagnostics: dict
    initial_seconds: float
    pending: bool = True
    derivative: np.ndarray | None = None


def initialize_state(x,ratio,dirs,cfg):
    """Assemble, factor, and solve one state without constructing the material tangent."""
    t0 = perf_counter()
    x = _check_x(x,cfg).copy()
    x.setflags(write=False)
    dirs = np.asarray(dirs,dtype=float)
    if dirs.ndim != 2 or dirs.shape[1] != 3 or np.any(np.linalg.norm(dirs,axis=1)<=0) or ratio <= 0:
        raise ValueError("The modal port contract requires nonzero 3D directions and positive frequency")
    grid,out,inside = _grid_basis(cfg)
    surfaces,epsilon,_ = _geometry(x,cfg,out,inside,False)
    modes,pol = polar_modes(dirs)
    problem = BatchedTransmission(surfaces,epsilon,grid,K*float(ratio),x[:3],modes,pol,-modes,pol)
    triangle = np.triu_indices(len(modes))
    wave = port_map(problem.response)[triangle]
    reciprocity = np.linalg.norm(problem.response-problem.response.T)/max(np.linalg.norm(problem.response),1e-30)
    info = dict(state_unknowns=len(problem.system),state_residual=float(problem.residual()),
                state_reciprocity=float(reciprocity),state_geometry_quadrature=len(grid.weight),
                state_interfaces=len(surfaces))
    return PreparedState(x,cfg,problem,wave,triangle,info,perf_counter()-t0)


def read_state(state,jac=False):
    """Read an existing prediction and optionally add its tangent, with incremental counts."""
    t0 = perf_counter()
    fresh_tangent = jac and state.derivative is None
    if fresh_tangent:
        _,out,inside = _grid_basis(state.cfg)
        _,_,geo = _geometry(state.x,state.cfg,out,inside,True)
        lay = layout(state.cfg)
        directions = np.eye(lay.size)
        deps = [directions[4]+1j*directions[5]]
        if state.cfg.shell:
            deps.append(np.zeros(lay.size) if lay.cavity is None else
                        directions[lay.cavity.start]+1j*directions[lay.cavity.start+1])
        response_jac = state.problem.jacobian(geo,np.asarray(deps),directions[:3])
        state.derivative = port_map(state.problem.response,response_jac)[1][state.triangle]
    count = len(state.problem.tx)
    counts = dict(state.diagnostics,trace_rhs=count if state.pending else 0,
                  trace_tangent_rhs=count*len(state.x) if fresh_tangent else 0,
                  trace_factorizations=int(state.pending),
                  trace_seconds=(state.initial_seconds if state.pending else 0)+perf_counter()-t0)
    state.pending = False
    return state.wave.copy(),state.derivative.copy() if jac else None,counts


def predict(x,ratio,dirs,cfg,jac=True):
    """Return original reciprocal Port waves, their exact derivatives, and work counts."""
    return read_state(initialize_state(x,ratio,dirs,cfg),jac)
