"""ROI-resolved Ewald cells and unit-noise real near-field Born on DCT(5×5)."""

from argparse import ArgumentParser
import csv
import json
import time

from common import HERE, LAYOUTS, directions, load, np, receiver_operator


def dct_basis(side):
    pts = (np.arange(side)+.5)/side
    c = np.cos(np.pi*pts[:, None]*np.arange(5))*np.sqrt(2/side)
    c[:, 0] /= np.sqrt(2)
    return np.einsum("yp,xq->yxpq", c, c).reshape(side**2, 25)


def geometry_row(case, layout, arrays):
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    operator = receiver_operator(arrays)
    basis = dct_basis(case["side"])
    source_angles = 360*arrays["source_ids"]//len(case["calibration"])
    receiver_count = 72 if case["year"] == "2001" else 360
    receiver_angles = 360*arrays["receiver_ids"]//receiver_count
    tx_dir = directions(source_angles)
    rx_dir = directions(receiver_angles)
    born, ewald = [], []
    for source, (mask, ids) in enumerate(zip(arrays["valid_mask"].T, arrays["rx_ids"], strict=True)):
        selected = ids[mask]
        born.append(operator[selected] @ (arrays["E"][:, source, None]*basis))
        ewald.append(float(arrays["k"])*(tx_dir[source]+rx_dir[selected]))
    matrix = np.vstack(born)
    realified = np.vstack((matrix.real, matrix.imag))
    spectrum = np.linalg.svd(realified, compute_uv=False)
    reciprocal_cell = 2*np.pi/case["width"]
    cells = np.unique(np.rint(np.vstack(ewald)/reciprocal_cell).astype(int), axis=0)
    eligible = case["geometry"][layout]
    assert len(cells) == eligible["q_roi_bins"] and len(matrix) == eligible["count"]
    return dict(case=case["case"], year=case["year"], cluster=case["cluster"],
                tier=case["tier"], GHz=case["frequency_GHz"], layout=layout, edges=len(matrix),
                ROI_L_m=case["width"], q_cell_bin_count=len(cells),
                q_area_rad2_m2=float(len(cells)*reciprocal_cell**2),
                q_occupied_per_edge=len(cells)/len(matrix), DCT_dimension=25,
                sigma_min_unit_noise=float(spectrum[-1]), sigma_max=float(spectrum[0]),
                sigma_min_by_max=float(spectrum[-1]/spectrum[0]),
                effective_rank_relative_1e_6=int(np.sum(spectrum>1e-6*spectrum[0])),
                incident_energy_proxy=eligible["incident_proxy"],
                mean_empty_fit_error=float(np.mean(case["empty_validation_relative"])),
                mean_empty_cylinder_error=float(np.mean(case["empty_cyl_validation_relative"])),
                calc_cpu=time.process_time()-started_cpu, calc_wall=time.perf_counter()-started_wall)


def main():
    cli = ArgumentParser()
    cli.add_argument("--out", type=type(HERE), default=HERE)
    out = cli.parse_args().out
    cases = json.loads((out/"CASES_AND_MASKS.json").read_text())
    rows = []
    for case in cases:
        for layout in LAYOUTS:
            arrays = load(out/"online"/f"{case['case']}__{layout}.npz")
            rows.append(geometry_row(case, layout, arrays))
    with (out/"GEOMETRY.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("geometry receipts", len(rows), flush=True)


if __name__ == "__main__":
    main()
