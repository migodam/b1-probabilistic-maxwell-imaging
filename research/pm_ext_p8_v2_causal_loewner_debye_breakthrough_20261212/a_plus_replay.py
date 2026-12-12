"""Recheck primary identities, augmented selection and modal strengths without labels."""
from a_replay import BASE, HERE, high_precision, modal, selection, np, json
from collections import Counter
import csv

KEYS=("q","x","poles","coeff","pre_coeff","order")


def read(path):
    return json.loads(path.read_text())


def verify(group):
    high_precision.clear()
    root=BASE/group
    fresh=bool(group=="fresh")
    manifest=read(root/"sealed.json")
    rows,models,attempts=[],[],[]
    def inspect(name,d,z,key,r):
        delta,impulse,complex_h=modal(z,name,r,d["scale"])
        models.append(dict(batch=group,id=key,method=name,rel_q=delta,
                           rel_hsv_impulse=impulse,rel_hsv_complex=complex_h))
    def threshold(r):
        return r["sse"]>d["N"]+5*np.sqrt(2*d["N"]) and d["local_sse"]<.8*d["N"]
    for key in manifest["ids"]:
        rootfile=root/"predictions"/key
        meta=read(rootfile.with_suffix(".json"))
        main=meta["primary"] if fresh else read(BASE/"predictions"/(key+".json"))
        assert meta["id"]==key
        d=main["robust_fit"] or main["fit"]
        primary=selection(d,"minimal")
        plus=meta["plus"]
        trials=plus["candidates"]
        for phase,pool in ([("raw",main["fit"]["candidates"]),
                            ("repair",main["robust_fit"]["candidates"] if main["robust_fit"] else [])]
                           if fresh else [])+[("plus",trials)]:
            for r in pool:
                attempts.append(dict(batch=group,id=key,phase=phase,
                     **{k:v for k,v in r.items() if k!="modes"},
                     rejected=sum(m["reject"] for m in r.get("modes",[]))))
        assert primary["sse"]==plus["original_sse"]
        assert plus["triggered"]==threshold(primary)
        assert d["N"]==plus["N"] and d["local_sse"]==plus["local_sse"]
        valid=[r for r in d["candidates"]+trials if not r["failure"]]
        for r in valid:
            N=d["N"]
            k=r["k"]
            assert abs(r["bic"]-r["sse"]-k*np.log(N))<1e-7*(1+abs(r["sse"]))
            assert abs(r["aicc"]-r["sse"]-2*k*N/(N-k-1))<1e-7*(1+abs(r["sse"]))
            assert r["admitted"]==(not any(m["reject"] for m in r["modes"]))
        winner=min((r for r in valid if r["admitted"]),key=lambda r:r["bic"])
        assert winner["index"]==plus["selected"] and winner["certified"]
        assert winner["sse"]==plus["sse"] and winner["order"]==plus["order"]
        assert plus["changed"]==(winner["index"]!=primary["index"])
        if plus["triggered"]:
            direct={r["order"] for r in d["candidates"]+trials if not r["pruned"]}
            assert set(range(17))<=direct
            if threshold(winner):
                assert set(range(21))<=direct
        else:
            assert not trials
        with np.load(rootfile.with_suffix(".npz"),allow_pickle=False) as z:
            assert bool(z["plus_triggered"])==plus["triggered"]
            assert int(z["plus_order"])==winner["order"]
            if not fresh:
                with np.load(BASE/"predictions"/(key+".npz"),allow_pickle=False) as legacy:
                    for k in ["n","frequency_hz","shift_bins","dropped","phase_rad"]+["robust_"+x for x in KEYS]:
                        assert np.array_equal(z[k],legacy[k])
            else:
                for name in ["v1","minimal","bic_only","hsv_only"]:
                    inspect(name,main["fit"],z,key,selection(main["fit"],name))
                inspect("robust",d,z,key,primary)
            if not plus["changed"]:
                for k in KEYS:
                    assert np.array_equal(z["robust_"+k],z["plus_"+k])
            inspect("plus",d,z,key,winner)
            rows.append(dict(id=key,triggered=plus["triggered"],changed=plus["changed"],
                             selected=winner["index"],order=winner["order"],
                             threshold_slack=plus["threshold"]-primary["sse"],
                             still_triggered=bool(threshold(winner)),twenty_limit=winner["stop"]==0,
                             fallback=winner["fallback"],pre_certified=winner["pre_certified"]))
    assert manifest["triggered"]==sum(r["triggered"] for r in rows)
    assert manifest["changed"]==sum(r["changed"] for r in rows)
    result=dict(n=len(rows),checked_models=len(models),attempts=len(attempts),
                max_q=max(r["rel_q"] for r in models),max_hsv_impulse=max(r["rel_hsv_impulse"] for r in models),
                max_hsv_complex=max(r["rel_hsv_complex"] for r in models),
                precision_modes=len(high_precision),
                impulse_mp_error=max((r[4] for r in high_precision),default=0),
                original_mp_error=max((r[6] for r in high_precision),default=0),
                stop20=sum(r["twenty_limit"] for r in rows),
                fallback=sum(r["fallback"] for r in rows),
                pre_certified=sum(r["pre_certified"] for r in rows),
                plus_orders=dict(Counter(r["order"] for r in rows)),
                matched_original_predictions=sum(not r["changed"] for r in rows),
                still_triggered=sum(r["still_triggered"] for r in rows))
    for table,content in [("attempts",attempts),("checks",models),("decisions",rows)]:
        with (HERE/"evidence"/f"a_fit_{group}_{table}.csv").open("w",newline="") as stream:
            columns=list(dict.fromkeys(k for r in content for k in r))
            writer=csv.DictWriter(stream,fieldnames=columns,lineterminator="\n")
            writer.writeheader()
            writer.writerows(content)
    return result


if __name__=="__main__":
    out={group:verify(group) for group in ["plus","fresh"]}
    print(out)
    (HERE/"evidence"/"a_fit_plus_replay.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
