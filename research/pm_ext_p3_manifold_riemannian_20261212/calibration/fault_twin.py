"""Fault injection into the frozen circuit_twin.make_board. Only two bridge controls differ."""
from circuit_twin import Circuit, R_DIFF, R_WITNESS, R_LABEL_4, isolated_cap_ff, ring_edges
import numpy as np
def make_board(f, n, state, corner, bypass_ff=0., drift=0., jitter=0., seed=0,
               jump="", ladder=False, tail_ff=0., witness=False, bridge_half_mm=4., stuck=()):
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
        switch(bridge_common[i], a, state == "ring" and k not in stuck)
        switch(bridge_common[j], b, state == "ring" and k not in stuck)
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
