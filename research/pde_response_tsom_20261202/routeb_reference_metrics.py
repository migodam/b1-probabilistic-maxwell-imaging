"""Quantify the actual error in paid early and low-frequency reference materials."""
from __future__ import annotations

import numpy as np

from routeb_data import load_diagnostic
from routeb_tables import HERE, export_csv
from routeb_diagnostics import CFG


def run():
    table = []
    for cid in CFG["layer2_cases"]:
        item = load_diagnostic(cid)
        truth = item.material_reference.reshape(-1)
        case = item.case
        inside = truth > .1*truth.max()
        roi = case.roi_L
        centers = case.centers
        signal = truth - case.lower
        centroid = signal @ centers / signal.sum()
        for label, snapshot in (("early",item.early),("warm1",item.warm),("warm2",item.warm_2lambda)):
            if snapshot is None:
                continue
            m = snapshot.material.reshape(-1)
            m_signal = np.maximum(m-case.lower,0.)
            est = m_signal @ centers / max(m_signal.sum(),1e-20)
            threshold = .5*truth.max()
            array = dict(case=cid,reference=label,grid=case.side,paid_wall_s=snapshot.paid_wall_s,
                         paid_train_residual=snapshot.train_residual, source=snapshot.archive,
                         material_L2=float(np.linalg.norm(m-truth)/np.linalg.norm(truth)),
                         inside_L2=float(np.linalg.norm(m[inside]-truth[inside])/np.linalg.norm(truth[inside])),
                         inside_mean_amplitude_ratio=float(m[inside].mean()/truth[inside].mean()),
                         estimated_mass_outside_target_fraction=float(m_signal[~inside].sum()/max(m_signal.sum(),1e-20)),
                         centroid_offset_fraction_ROI=float(np.linalg.norm(est-centroid)/roi),
                         iou=float(((m>threshold)&(truth>threshold)).sum()/((m>threshold)|(truth>threshold)).sum()))
            table.append(array)
    export_csv(HERE/"REFERENCE_MATERIALS.csv",table)


if __name__=="__main__":
    run()
