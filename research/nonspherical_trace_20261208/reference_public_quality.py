"""Collect reference receipts without publishing any held-out angles, fields or material parameters."""

import json

import numpy as np

from generate_groups import BLIND, DEV, DESIGN_GROUPS, HERE, LEGAL_GROUPS, OUT, ROUND_STRESS_ID, SIGMA

FIELDS=("obs","ratio","directions")
HIDDEN=("hold_port","hold_freq")


def blind_readout(ident):
    with np.load(OUT/"legal"/(ident+".npz"),allow_pickle=False) as legal:
        expected={"sigma","identity"}|{group+"_"+suffix for group in LEGAL_GROUPS for suffix in FIELDS}
        assert set(legal.files)==expected
        assert float(legal["sigma"])==SIGMA
        for group in LEGAL_GROUPS:
            assert legal[group+"_obs"].shape==(36,) and legal[group+"_directions"].shape==(4,3)
            assert np.iscomplexobj(legal[group+"_obs"])
        with np.load(OUT/"sealed"/(ident+".npz"),allow_pickle=False) as blinded:
            assert np.array_equal(legal["base_directions"],legal["repeat_directions"])
            assert np.array_equal(blinded["base_clean"],blinded["repeat_clean"])
            assert not np.array_equal(blinded["base_noise"],blinded["repeat_noise"])
            for group in HIDDEN:
                assert blinded[group+"_obs"].shape==(10,)
                assert blinded[group+"_directions"].shape==(2,3)
                target=blinded[group+"_directions"]
                target=target/np.linalg.norm(target,axis=1,keepdims=True)
                candidate=np.concatenate([a for _,a in (*DESIGN_GROUPS.values(),*LEGAL_GROUPS.values())])
                candidate=candidate/np.linalg.norm(candidate,axis=1,keepdims=True)
                assert np.max(np.abs(target@candidate.T))<1.-1e-6
            return json.loads(str(blinded["reference_info"]))


def main():
    physical=json.loads((OUT/"data_geometry_validation.json").read_text())
    rows=[]
    for ident in (*DEV,*BLIND):
        q=json.loads((OUT/"data_quality"/(ident+".json")).read_text())
        if ident in DEV:
            with np.load(OUT/"dev"/(ident+".npz"),allow_pickle=False) as data:
                ledger=json.loads(str(data["reference_info"]))
        else:
            ledger=blind_readout(ident)
        final=[v[-1] for name,v in ledger.items() if name!="repeat"]
        q.update(geometry_certificate=physical[ident],
                 final_source_counts=sorted({r["poles"] for r in final}),
                 maximum_final_check_jump=float(max(r["independent_test_jump_relative"] for r in final)),
                 no_held_geometry_in_legal=ident not in DEV)
        rows.append(q)
    stress=OUT/"data_reference"/"stress_closer"/"1.0"/"comparisons.json"
    q=dict(noise_sigma=SIGMA,replayed_reference_pair_gate_sigma=.1,
           independently_qualified=[r["id"] for r in rows if r["id"] in BLIND and r["all_reference_pass"]],
           public_development=list(DEV),unqualified_stress=ROUND_STRESS_ID,
           stress_closer_layout_comparison=json.loads(stress.read_text()),cases=rows)
    (HERE/"reference_quality.json").write_text(json.dumps(q,ensure_ascii=False,indent=2)+"\n")
    for row in rows:
        print(row["id"],row["class_"],max(row["matrix_pair_sigma"].values()),row["all_reference_pass"],
              row["geometry_certificate"],flush=True)


if __name__=="__main__":
    main()
