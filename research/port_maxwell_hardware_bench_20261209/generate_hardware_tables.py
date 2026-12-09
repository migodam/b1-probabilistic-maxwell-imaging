#!/usr/bin/env python3
"""Write the switched board pin/net, control, and per-assembly BOM tables."""

from collections import Counter
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "2P_PARK": (2, "FLOAT", "PARK", True),
    "2P_C": (2, "FLOAT", "C", True),
    "2P_R": (2, "FLOAT", "R", True),
    "2P_SHARED_C": (2, "FLOAT", "SHARED_C", True),
    "4P_RING": (4, "RING", "PARK", True),
    "4P_LADDER": (4, "LADDER", "PARK", True),
    "4P_RING_C": (4, "RING", "C", True),
    "4P_LADDER_C": (4, "LADDER", "C", True),
    "4P_RING_THRU": (4, "RING", "PARK", False),
    "4P_LADDER_THRU": (4, "LADDER", "PARK", False),
}
PARTS = {
    "MEMS": ("Analog Devices", "ADGM1304JCPZ-RL7", "CP-24-9 5x4 mm with two EP", "4 independently controlled MEMS SPST arms", 102.87, "https://www.digikey.com/en/products/detail/analog-devices-inc/ADGM1304JCPZ-RL7/8753245"),
    "SHIFT": ("Texas Instruments", "SN74HC595PWR", "TSSOP-16 PW", "3.3 V output latch", 0.66, "https://www.ti.com/product/SN74HC595/part-details/SN74HC595PWR"),
    "R23": ("TE Connectivity", "CPF0402B23R2E1", "0402", "23.2 Ω ±0.1% thin film", 0.33, "https://www.te.com/en/product-9-1879212-5.html"),
    "R24": ("TE Connectivity", "CPF0402B24R9E1", "0402", "24.9 Ω ±0.1% thin film", 0.33, "https://www.te.com/en/product-9-1879212-8.html"),
    "R34": ("TE Connectivity", "CPF0402B34R8E1", "0402", "34.8 Ω ±0.1% thin film", 0.33, "https://www.te.com/en/product-1-1879213-3.html"),
    "R48": ("Panasonic Industry", "ERA-2AEB48R7X", "0402", "48.7 Ω ±0.1% thin film", 0.13, "https://industrial.panasonic.com/jp/products/pt/high-precision-chip-resistors/models/ERA2AEB48R7X"),
    "R63": ("Panasonic Industry", "ERA-2AEB63R4X", "0402", "63.4 Ω ±0.1% thin film", 0.33, "https://industrial.panasonic.com/sa/products/pt/high-precision-chip-resistors/models/ERA2AEB63R4X"),
    "R97": ("Panasonic Industry", "ERA-2AEB97R6X", "0402", "97.6 Ω ±0.1% thin film", 0.15, "https://www.digikey.com/en/products/detail/panasonic-industry/ERA-2AEB97R6X/2025963"),
    "R196": ("Panasonic Industry", "ERA-2AEB1960X", "0402", "196 Ω ±0.1% thin film", 0.15, "https://www.digikey.com/en/products/detail/panasonic-industry/ERA-2AEB1960X/2025988"),
    "R348": ("Vishay Dale", "TNPW0402348RBEED", "0402", "348 Ω ±0.1% thin film", 0.35, "https://www.digikey.com/en/products/detail/vishay-dale/TNPW0402348RBEED/9448494"),
    "PARK": ("YAGEO", "RC0402FR-0749R9L", "0402", "49.9 Ω ±1% RF park", 0.10, "https://www.ti.com/lit/ug/sprui77c/sprui77c.pdf"),
    "JUMPER": ("YAGEO", "RC0402JR-070RL", "0402", "0 Ω RF jumper", 0.10, "https://www.digikey.com/en/products/detail/yageo/RC0402JR-070RL/726406"),
    "BLEED": ("Multicomp Pro", "MCRE000262", "0201", "10 MΩ ±1% RF node bleed", 0.10, "https://uk.farnell.com/multicomp-pro/mcre000262/res-10m-1-0-05w-0201-thick-film/dp/2141416"),
    "R100K": ("YAGEO", "RC0402FR-07100KL", "0402", "100 kΩ logic pull-down", 0.10, "https://www.ti.com/lit/ug/sprui77c/sprui77c.pdf"),
    "R10K": ("YAGEO", "RC0402FR-0710KL", "0402", "10 kΩ logic pull-up/down", 0.10, "https://www.ti.com/lit/ug/sprui77c/sprui77c.pdf"),
    "CCP": ("Murata", "GRM1555C2A470GA01D", "0402", "47 pF C0G 100 V charge pump", 0.15, "https://www.digikey.com/en/products/detail/murata-electronics/GRM1555C2A470GA01D/17865392"),
    "C100N": ("Murata", "GRM155R71C104JA88D", "0402", "100 nF X7R 16 V rail bypass", 0.10, "https://www.digikey.com/en/products/detail/murata-electronics/GRM155R71C104JA88D/702802"),
    "C10U": ("Murata", "GRM188R61A106KE69D", "0603", "10 µF X5R 10 V rail bulk", 0.15, "https://www.murata.com/en-global/products/productdetail?partno=GRM188R61A106KE69D"),
    "CINJ": ("Murata", "GJM1555C1HR50WB01D", "0402", "0.5 pF ±0.05 pF C0G 50 V ΔP injection", 0.25, "https://www.digikey.be/en/products/detail/murata-electronics/GJM1555C1HR50WB01D/2593253"),
    "SMA": ("Molex", "73251-1150", "50 Ω End-launch SMA jack; board edge 1.57 mm", "Instrument/DUT launches", 8.00, "https://www.molex.com/content/dam/molex/molex-dot-com/products/automated/en-us/salesdrawingpdf/732/73251/732511150_sd.pdf"),
    "CTRL": ("3M", "D2510-6002-AR", "2x5 2.54 mm keyed shrouded THT", "Digital control and bench 3.3 V", 3.50, "https://www.digikey.com/en/products/detail/3m/D2510-6002-AR/1886312"),
}
GND = "RFGND"
VDD = "VDD_3V3"
MEMS_GROUND_PINS = (5, 6, 7, 8, 9, 11, 13, 14, 16, 17, 19, 21, 22, "EP1", "EP2")
RF_PIN = (20, 18, 12, 10)
LATCH_OUTPUT = (15, 1, 2, 3, 4, 5, 6, 7)


def write_csv(name, header, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def assembly(name, ports, graph, injection, series):
    rows = []
    quantities = Counter()
    control = [""] * (12 * ports)
    active_control = set()

    def add(refdes, part, pins, mounted=True):
        for pin, net in pins.items():
            rows.append((name, refdes, pin, net, part, int(mounted)))
        if mounted:
            quantities[part] += 1

    def two(refdes, part, a, b=GND, mounted=True):
        add(refdes, part, {1: a, 2: b}, mounted)

    def allocate(index, name):
        assert not control[index]
        control[index] = name
        two("RPD_" + name, "R100K", name)
        return name

    def switch(refdes, com, throw_nets, index_slots, rework=None, mounted=True):
        rf_pins = dict(zip(RF_PIN, throw_nets))
        io = {}
        for index, slot in enumerate(index_slots, 1):
            if slot is None:
                io[index] = GND
                continue
            signal = allocate(slot, f"EN_{refdes}_{index}")
            fitted = rework is None or rework.get(index, True)
            if fitted and mounted:
                active_control.add(signal)
            if rework is not None and index in rework:
                inside = f"CFG_{refdes}_{index}"
                two("JON_" + inside, "JUMPER", signal, inside, mounted=fitted)
                two("JOFF_" + inside, "JUMPER", inside, mounted=not fitted)
                io[index] = inside
            else:
                io[index] = signal
        vcp = f"VCP_{refdes}"
        pins = dict.fromkeys(MEMS_GROUND_PINS, GND)
        pins.update(rf_pins | io | {15: com, 23: VDD, 24: vcp})
        add(refdes, "MEMS", pins, mounted)
        two("CVDD_" + refdes, "C100N", VDD, mounted=mounted)
        two("CCP_" + refdes, "CCP", vcp, mounted=mounted)

    def edge(leg, left, right, left_throw, right_throw, on):
        ref = f"BR_{leg}_{left}{right}"
        a, b = f"XBP{left}_{left_throw}", f"XBP{right}_{right_throw}"
        if leg == "B":
            for node, suffix in ((a, "L"), (b, "R")):
                inner = f"{ref}_{suffix}"
                two("J_" + ref + "_" + suffix, "JUMPER", node, inner, mounted=on)
            a, b = f"{ref}_L", f"{ref}_R"
        part = "R196" if graph == "LADDER" else "R97"
        two("R_" + ref, part, a, b, mounted=on)

    shared_injection = injection == "SHARED_C"
    separate_injection = injection in ("C", "R")
    port_labels = ("R23", "R348") if ports == 2 else ("R23", "R34", "R63", "R348")
    for port, label in enumerate(port_labels, 1):
        p, h, ps, q = (f"{stem}{port}" for stem in ("P", "H", "PS", "Q"))
        add(f"JP{port}", "SMA", {1: p, 2: GND})
        add(f"JQ{port}", "SMA", {1: q, 2: GND})
        two(f"JSH{port}", "JUMPER", p, h)
        two(f"RP{port}", "BLEED", p)
        two(f"RH{port}", "BLEED", h)
        two(f"RQ{port}", "BLEED", q)
        shunt = [f"XSH{port}_{index}" for index in range(1, 5)]
        shared_here = port == 1 and shared_injection
        shunt_slots = [4 * (port - 1) + k for k in range(3)]
        switch(f"USH{port}", h, shunt, shunt_slots + [3 if shared_here else None])
        for index, part in enumerate(("R48", "R23", label), 1):
            two(f"RSH{port}_{index}", part, shunt[index - 1])
        two(f"RSH{port}_PARK", "PARK", shunt[3], mounted=not shared_here)
        if port == 1:
            injection_throws = [f"XINJ1_{k}" for k in range(1, 5)]
            two("JINJ1", "JUMPER", p, "PI1", mounted=separate_injection)
            two("RPI1", "BLEED", "PI1", mounted=separate_injection)
            injection_slot = None if shared_here else 3
            switch("UINJ1", "PI1", injection_throws, [injection_slot, None, None, None], mounted=separate_injection)
            for k in range(2, 5):
                two(f"RPKINJ1_{k}", "PARK", injection_throws[k - 1], mounted=separate_injection)
            injection_node = shunt[3] if shared_here else injection_throws[0]
            two("CINJ", "CINJ", injection_node, mounted=injection in ("C", "SHARED_C"))
            two("RINJ", "R97", injection_node, mounted=injection == "R")
            two("RBINJ", "BLEED", injection_node, mounted=injection in ("C", "SHARED_C"))
        bridge = [f"XBP{port}_{index}" for index in range(1, 5)]
        num_bridge_throws = {"FLOAT": 1, "RING": 2, "LADDER": 4}[graph]
        offset = 4 * ports + 4 * (port - 1)
        active = frozenset(range(num_bridge_throws))
        available = 4 if ports == 4 else 1
        bridge_straps = {3: graph == "LADDER", 4: graph == "LADDER"} if ports == 4 else None
        switch(f"UBP{port}", h, bridge, [
            offset + k if k < available else None for k in range(4)
        ], bridge_straps)
        for k, node in enumerate(bridge):
            if k in active or ports == 4:
                two(f"RBBP{port}_{k + 1}", "BLEED", node, mounted=k in active)
            if k not in active or ports == 4:
                two(f"RPKBP{port}_{k + 1}", "PARK", node, mounted=k not in active)
        two(f"JSER{port}", "JUMPER", p, ps)
        if not series:
            two(f"RTHRU{port}", "JUMPER", ps, q)
            continue

        two(f"RPS{port}", "BLEED", ps)
        for side, common in (("P", ps), ("Q", q)):
            dp = f"UD{side}{port}"
            prefix = f"XD{side}{port}"
            throws = [f"{prefix}_{k}" for k in range(1, 5)]
            # P-A, P-B, Q-A, Q-B are separate fault-injection bits.
            offset = 8 * ports + 4 * (port - 1) + (0 if side == "P" else 2)
            switch(dp, common, throws, [None, offset, offset + 1, None])
            for k, part in enumerate(("PARK", "BLEED", "BLEED", "PARK"), 1):
                two(f"RD{side}{port}_{k}", part, f"{prefix}_{k}")
        two(f"RA{port}", "JUMPER", f"XDP{port}_2", f"XDQ{port}_2")
        two(f"RB{port}", "R24", f"XDP{port}_3", f"XDQ{port}_3")

    if graph == "FLOAT":
        edge("A", 1, 2, 1, 1, True)
    else:
        for i in range(1, 5):
            j = i % 4 + 1
            edge("A", i, j, 1, 2, True)
            edge("B", i, j, 3, 4, graph == "LADDER")

    slot_rows = []
    for register in range(len(control) // 8):
        refdes = f"UCT{register + 1}"
        pins = {
            8: GND, 10: VDD, 11: "SHIFT_CLK", 12: "LATCH_CLK",
            13: "OE_N", 14: "SER_IN" if register == 0 else f"CHAIN{register}",
            16: VDD, 9: f"CHAIN{register + 1}" if register + 1 < len(control) // 8 else "NC",
        }
        for k, pin in enumerate(LATCH_OUTPUT):
            index = 8 * register + k
            pins[pin] = control[index] or "NC"
            slot_rows.append((name, index, refdes, pin, pins[pin]))
        add(refdes, "SHIFT", pins)
        two("CVDD_" + refdes, "C100N", VDD)
    add("JCTRL", "CTRL", {
        1: VDD, 2: GND, 3: "SER_IN", 4: GND, 5: "SHIFT_CLK", 6: GND,
        7: "LATCH_CLK", 8: GND, 9: "OE_N", 10: GND,
    })
    two("RPU_OE", "R10K", "OE_N", VDD)
    for node in ("SER_IN", "SHIFT_CLK", "LATCH_CLK"):
        two("RPD_" + node, "R10K", node)
    two("CBULK", "C10U", VDD)

    def mask(signals):
        assert active_control.issuperset(signals)
        return f"0x{sum(1 << control.index(signal) for signal in signals):0{len(control) // 4}X}"

    series_a = [signal for signal in control if signal.startswith(("EN_UDP", "EN_UDQ")) and signal.endswith("_2")]
    series_b = [signal for signal in control if signal.startswith(("EN_UDP", "EN_UDQ")) and signal.endswith("_3")]
    graph_en = [signal for signal in control if signal.startswith("EN_UBP") and signal in active_control]
    states = [("ALL_OPEN", [], "RF blank: startup, shutdown, or no-injection A/B break")]
    injection = None
    if separate_injection or shared_injection:
        injection = "EN_USH1_4" if shared_injection else "EN_UINJ1_1"
        if series:
            states.append(("Sdn_BREAK_deltaP", [injection], "RF blank: open A/B, retain injection"))
    for state, throw, use_bridge, use_series in (
        ("Y0", None, False, series_a), ("Y1_g", 1, False, series_a),
        ("Y2_2g", 2, False, series_a), ("Y3_label", 3, False, series_a),
        ("Y4_bridge", 1, True, series_a), ("Sdn", None, False, series_b),
    ):
        if state == "Sdn" and not series:
            continue
        enabled_shunts = [] if throw is None else [f"EN_USH{i}_{throw}" for i in range(1, ports + 1)]
        selected = list(use_series) + enabled_shunts + (graph_en if use_bridge else [])
        note = "shunt break: retain arm A" if state == "Y0" else "normal"
        states.append((state, selected, note))
        if injection is not None:
            note = "shared neck negative control" if shared_injection else "independent p1 injection"
            if state == "Y0":
                note += "; shunt break retains arm A and injection"
            states.append((state + "_deltaP", selected + [injection], note))
    state_rows = [(name, state, mask(signals), ";".join(signals), notes) for state, signals, notes in states]
    assert len(rows) == len({(refdes, pin) for _, refdes, pin, *_ in rows})
    assert len(control) == len(slot_rows)
    assert sum(bool(signal) for signal in control) == quantities["R100K"]
    resistive = {"PARK", "BLEED", "R23", "R24", "R34", "R48", "R63", "R97", "R196", "R348", "JUMPER"}
    passive = {}
    for _, refdes, pin, net, part, populated in rows:
        if populated and part in resistive:
            passive.setdefault(refdes, []).append(net)
    def check_dc_bleed(open_jumpers):
        grounded = {GND}
        for _ in range(len(passive)):
            prior = set(grounded)
            for refdes, nets in passive.items():
                if not refdes.startswith(open_jumpers) and grounded.intersection(nets):
                    grounded.update(nets)
            if prior == grounded:
                break
        for _, refdes, pin, net, part, populated in rows:
            if populated and part == "MEMS" and pin in (*RF_PIN, 15):
                assert net in grounded, (name, open_jumpers, refdes, pin, net)

    check_dc_bleed(())
    check_dc_bleed(("JSH",))
    check_dc_bleed(("JSER",))
    check_dc_bleed(("JINJ",))
    return rows, quantities, slot_rows, state_rows


def main():
    pins, controls, states = [], [], []
    pcb_counts = {}
    for name, options in VARIANTS.items():
        board_pins, pcb_counts[name], board_control, board_states = assembly(name, *options)
        pins.extend(board_pins)
        controls.extend(board_control)
        states.extend(board_states)
    write_csv("pcb_connectivity.csv", ("variant", "refdes", "pin", "net", "BOM_key", "populate"), pins)
    write_csv("control_bits.csv", ("variant", "bit_index_lsb_zero", "latch_refdes", "latch_pin", "net"), controls)
    write_csv("switch_table.csv", ("variant", "state", "latched_mask", "enable_nets", "note"), states)
    write_csv(
        "bom.csv",
        ("BOM_key", "manufacturer", "MPN", "package", "description", "budget_USD_each", "part_source", *VARIANTS),
        [(part, *data, *(counts[part] for counts in pcb_counts.values())) for part, data in PARTS.items()],
    )
    for variant, counts in pcb_counts.items():
        value = sum(PARTS[part][4] * count for part, count in counts.items())
        print(f"{variant}: {sum(counts.values())} parts; {counts['MEMS']} MEMS; USD {value:.2f} at BOM budget rates")


if __name__ == "__main__":
    main()
