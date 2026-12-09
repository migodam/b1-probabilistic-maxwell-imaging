"""Reciprocal, passive nodal digital twin in physical ohms, farads and metres."""

from dataclasses import dataclass

import numpy as np

from touchstone_io import Z0, blocks, sym, y_to_s

C0 = 299792458.0
R_LABEL_4 = (23.2, 34.8, 63.4, 348.)
R_DIFF = 24.9
R_WITNESS = 68.1


@dataclass(frozen=True)
class Corner:
    lead_nh: float = .55
    pad_ff: float = 100
    isolation_db: float = 42
    ron_ohm: float = 1.6
    coff_ff: float = 40


CORNERS = {
    "nominal": Corner(),
    "high_parasitic": Corner(lead_nh=.8, pad_ff=150, isolation_db=35),
    "low_parasitic": Corner(lead_nh=.3, pad_ff=50, isolation_db=50),
}


class Circuit:
    """One list of nodal stamps evaluated on the entire frequency grid."""

    def __init__(self, frequency, ports):
        self.frequency = frequency
        self.w = 2*np.pi*frequency
        self.size = ports
        self.stamps = []

    def node(self):
        self.size += 1
        return self.size - 1

    def ground(self, node, admittance):
        self.stamps.append((node, node, admittance))

    def edge(self, a, b, admittance):
        self.ground(a, admittance)
        self.ground(b, admittance)
        self.stamps.extend(((a, b, -admittance), (b, a, -admittance)))

    def cap(self, a, b, capacitance):
        self.edge(a, b, 1j*self.w*capacitance)

    def line(self, a, b, mm, z=50, eps0=2.78, dispersion=.10, loss_scale=1.):
        fg = self.frequency/1e9
        eps = eps0 + dispersion*(fg/4)**2
        theta = mm/1000 * (
            loss_scale*(.135*np.sqrt(fg) + .043*fg) + 1j*self.w*np.sqrt(eps)/C0
        )
        self.ground(a, 1/(z*np.tanh(theta)))
        self.ground(b, 1/(z*np.tanh(theta)))
        cross = -1/(z*np.sinh(theta))
        self.stamps.extend(((a, b, cross), (b, a, cross)))

    def reduce(self, ports):
        y = np.zeros((len(self.w), self.size, self.size), complex)
        for a, b, admittance in self.stamps:
            y[:, a, b] += admittance * Z0
        d = y[:, ports:, ports:]
        if d.shape[-1] == 0:
            return y
        return sym(y[:, :ports, :ports] - y[:, :ports, ports:]
                   @ np.linalg.solve(d, y[:, ports:, :ports]))


def ring_edges(n, ladder=False):
    ring = [(0, 1)] if n == 2 else [(i, (i+1) % n) for i in range(n)]
    return ring + ring if ladder and n == 4 else ring


def series_isolation_db(cap_ff, freq=4e9):
    cap = np.asarray(cap_ff, float)
    x = 2*Z0*(2*np.pi*freq)*cap*1e-15
    with np.errstate(divide="ignore"):
        return -20*np.log10(x/np.sqrt(1+x*x))


def isolated_cap_ff(isolation_db, freq=4e9):
    t = 10**(-isolation_db/20)
    return 1e15*t/(2*Z0*(2*np.pi*freq)*np.sqrt(1-t*t))


def make_board(f, n, state, corner, bypass_ff=0., drift=0., jitter=0., seed=0,
               jump="", ladder=False, tail_ff=0., witness=False, bridge_half_mm=4.):
    c = Circuit(f, ports=2*n)
    ports = 2*n
    r_tol = np.random.default_rng(65111 + n)
    repeat = np.random.default_rng(seed)
    pin_l = corner.lead_nh * 1e-9
    pad = corner.pad_ff * 1e-15

    def rl(r, nh=.18):
        return r * (1 + .0006*r_tol.uniform(-1, 1) + drift + jitter*repeat.uniform(-1, 1)) \
            + 1j*c.w*nh*1e-9

    def face(node, scale):
        c.ground(node, 1/10e6 + 1j*c.w*pad*scale)

    def switch(in_node, out_node, on):
        face(out_node, .98 + .04*r_tol.random())
        ron = corner.ron_ohm * (1 + .16*r_tol.uniform(-1, 1)
                               + drift + jitter*repeat.uniform(-1, 1))
        ron += 0.18 * (f/4e9)**.6
        contact = ron if on else 1/(1j*c.w*corner.coff_ff*1e-15 + 1e-9)
        c.edge(in_node, out_node, 1/(2j*c.w*pin_l + contact))

    def park(common):
        out = c.node()
        switch(common, out, False)
        c.ground(out, 1/rl(49.9))

    def resistor(a, b, r):
        c.edge(a, b, 1/rl(r))
        c.cap(a, b, 12e-15)

    for p in range(n):
        q = n+p
        shunt = c.node()
        c.line(p, shunt, 1.65+.05*np.sin(p))
        face(shunt, 1.)
        tags = (R_LABEL_4[0], R_LABEL_4[-1]) if n == 2 else R_LABEL_4
        for j, (ohm, enabled) in enumerate((
            (48.7, state in ("g", "ring")), (23.2, state == "two_g"),
            (tags[p], state == "label"),
        )):
            out, land = c.node(), c.node()
            switch(shunt, out, enabled)
            c.line(out, land, .85+.15*j)
            c.ground(land, 1/rl(ohm) + 1j*c.w*12e-15)
        if p == 0 and jump.startswith("shared"):
            out = c.node()
            switch(shunt, out, jump == "shared_cap")
            c.ground(out, 1/10e6 + 1j*c.w*.5e-12)
        else:
            park(shunt)
            if p == 0:
                common, out = c.node(), c.node()
                c.line(p, common, 1.4)
                face(common, 1.)
                switch(common, out, jump == "cap")
                c.ground(out, 1/10e6 + 1j*c.w*.5e-12)
                for _ in range(3):
                    park(common)
        left, right = c.node(), c.node()
        c.line(p, left, 2.0+.07*p)
        c.line(q, right, 2.4-.08*p)
        face(left, 1.); face(right, 1.)
        arm_values = (.06, R_DIFF, R_WITNESS) if witness else (.06, R_DIFF)
        selected = {"series": 1, "series_witness": 2}.get(state, 0)
        for arm, value in enumerate(arm_values):
            a, b = c.node(), c.node()
            ra, rb = c.node(), c.node()
            enabled = (arm == selected)
            switch(left, a, enabled)
            switch(right, b, enabled)
            c.line(a, ra, 1.7+.2*arm)
            c.line(b, rb, 1.45+.2*arm)
            resistor(ra, rb, value)
        for node in (left, right):
            for _ in range(4 - len(arm_values)):
                park(node)
        # Distributed residual guard leakage seen in either state, in addition to Coff.
        c.cap(p, n+(p+1) % n, isolated_cap_ff(corner.isolation_db)*1e-15)
        if p == 0 and tail_ff:
            c.ground(q, 1j*c.w*tail_ff*1e-15)

    bridge_common = [c.node() for _ in range(n)]
    for p, common in enumerate(bridge_common):
        c.line(p, common, 1.85)
        face(common, 1.)
    incident = np.zeros(n, int)
    for k, (i, j) in enumerate(ring_edges(n, ladder)):
        incident[i] += 1
        incident[j] += 1
        a, b, l, r = (c.node() for _ in range(4))
        switch(bridge_common[i], a, state == "ring")
        switch(bridge_common[j], b, state == "ring")
        c.line(a, l, bridge_half_mm + .06*((k % 4) - 1.5), z=55)
        c.line(b, r, bridge_half_mm - .06*((k % 4) - 1.5), z=55)
        resistor(l, r, 196. if ladder and n == 4 else 97.6)
        # Copper capacitance is present in all states. It now connects to a
        # mostly floating node when the bridge switch opens.
        if bypass_ff and k < (1 if n == 2 else n):
            c.cap(l, n+j, bypass_ff*1e-15)
    for common, degree in zip(bridge_common, incident):
        for _ in range(4-degree):
            park(common)
    return c.reduce(ports)


def resistor_fixture(f, n, seed, target=False):
    """Independent circuit family; returns normalized bare q admittance."""
    rng = np.random.default_rng(73 + 100*seed + n)
    c = Circuit(f, n)
    for p in range(n):
        r = [103., 71., 127.][seed] * rng.uniform(.73, 1.28)
        cp = rng.uniform(.12, .52) * 1e-12
        r_series = rng.uniform(125, 230)
        lp = rng.uniform(1.5, 8.) * 1e-9
        c.ground(p, 1/r + 1j*c.w*cp + 1/(r_series + 1j*c.w*lp))
        if target and p % 2 == 0:
            c.ground(p, 1/(270.+40*p) + 1j*c.w*(.13+.04*p)*1e-12)
    for k, (a, b) in enumerate(ring_edges(n)):
        r = [143., 240., 97.][seed] * rng.uniform(.8, 1.2)
        l = rng.uniform(.7, 4) * 1e-9
        capacitance = rng.uniform(.17, .72) * 1e-12
        c.edge(a, b, 1/(r + 1j*c.w*l + 1/(1j*c.w*capacitance)))
        if target and k == 0:
            c.edge(a, b, 1/(470 + 1j*c.w*2.4e-9))
    return c.reduce(n)


def external_loads(f, n):
    values = {}
    for name in ("X1", "X2", "X3"):
        c = Circuit(f, n)
        for p in range(n):
            if name == "X1":
                c.ground(p, 1/(103+91*p))
            elif name == "X2":
                c.ground(p, 1/(330-21*p) + 1j*c.w*(.25+.13*p)*1e-12)
            else:
                c.ground(p, 1/(600+22*p))
        if name == "X3":
            for p, q in ring_edges(n):
                c.edge(p, q, 1/(194 + 1j*c.w*2.1e-9 + 1/(1j*c.w*.65e-12)))
        values[name] = c.reduce(n)
    return values


def feed(f, n, setup):
    c = Circuit(f, 2*n)
    for p in range(n):
        length = 318 + 19*p + [0, 1.1+1.6*p, 2.2+3.5*p][setup]
        z = 50. + 1.8*np.cos(p+0.5) + [0, -.85, 1.2][setup]
        c.line(p, n+p, length, z=z, eps0=2.05, dispersion=.026,
               loss_scale=[.65, .75, .86][setup])
    coax = y_to_s(c.reduce(2*n))
    if setup == 0:
        return coax
    a, b, cc, d = blocks(coax)
    phase = np.exp(-2j*np.pi*f*0.19e-9)
    mix = np.broadcast_to(np.diag(np.linspace(.84, .89, n)), (len(f), n, n)).astype(complex).copy()
    for j in range(0, n-1, 2):
        # A −20 dB scattering entry at the matched crosstalk block planes.
        mix[:, j, j+1] = mix[:, j+1, j] = .1*phase
    if setup == 2:
        mix *= np.exp(-2j*np.pi*f*36e-12)[:, None, None]
        mix[:, 0, 1] *= 0.92
    t = mix.swapaxes(-1, -2)
    return np.concatenate((np.concatenate((a, b@t), axis=-1),
                           np.concatenate((mix@cc, mix@d@t), axis=-1)), axis=-2)
