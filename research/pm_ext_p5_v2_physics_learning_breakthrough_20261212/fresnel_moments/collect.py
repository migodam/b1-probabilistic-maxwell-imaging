"""Run on the dedicated runtime only after terminal closure. No inputs or credentials exported."""
from pathlib import Path
import json
from zipfile import ZipFile, ZIP_DEFLATED


def read(path):
    return json.loads(path.read_text())


def collect(root, dest):
    base = root/"sealed"
    batch = read(base/"all_sealed.json")
    clock = read(base/"clock_sealed.json")
    assert len(batch["entries"]) == 6
    assert "CLOCK SEALED" in (root/"run.log").read_text()
    names = ["device.json","all_sealed.json","primary_sealed.json","clock_sealed.json","moments.json"]
    for record in batch["entries"]:
        t, a, last = record["target"],record["arm"],record["primary_step"]
        assert t in ("target-01","target-03") and a in ("C","B","D")
        folder = f"{t}/{a}/"
        post = read(base/folder/"diagnostic.json")
        assert last == post["step"]
        names.extend(folder+f for f in ("strict.json","diagnostic.json","coarse.npz",
                                        "fit.npz","primary.npz",f"held{last:02d}.npz"))
        names.extend(folder+f"step{k:02d}.npz" for k in range(last+1))
        for event in read(base/folder/"strict.json")["fine"]["trace"]:
            for trial in event["trials"]:
                if "moment_file" not in trial: continue
                assert a in ("B","D") and trial["attempt"] in (0,1)
                assert trial["moment_file"]==f"moment{event['step']:02d}_{trial['attempt']}.npz"
                names.append(folder+trial["moment_file"])
        if last > post["common"]:
            names.append(folder+"common.npz")
    for item in clock["traces"]:
        if item["extra"] is not None:
            assert item["target"] in ("target-01","target-03") and item["arm"] in ("B","C","D")
            assert item["file"] == f"tp{item['step']:02d}.npz"
            names.append(item["target"]+"/"+item["arm"]+"/"+item["file"])
    assert len(names)==len(set(names))
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
        for n in sorted(names):
            z.write(base/n,n)
        z.write(root/"run.log","run.log")
    print("PACKED",len(names)+1,dest.stat().st_size)


collect(Path("/content/mo"),Path("/content/mo_output.zip"))
