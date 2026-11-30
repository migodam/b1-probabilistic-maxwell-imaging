"""Material-blind extraction of the eight historical Track 4 conditions."""
import json
from pathlib import Path
import shutil

TARGET = Path(__file__).resolve().parent
MAIN = TARGET.parent
CASE_IDS = ("F01_dielTM_dec8f_02GHz", "F01_twodielTM_8f_02GHz") + tuple(
    f"F05_{name}TM_{f:02d}GHz" for name in ("FoamDielInt","FoamDielExt","FoamTwinDiel")
    for f in (6,8))


def main():
    cases = [p for p in json.loads((MAIN/"CASES_AND_MASKS.json").read_text()) if p["case"] in CASE_IDS]
    assert {c["case"] for c in cases} == set(CASE_IDS)
    for case in CASE_IDS:
        for collection, files in (("online",[f"{case}__{a}.npz" for a in ("continuous","interleaved")]),
                                  ("evaluation_geometry",[case+".npz"]),("held_fields",[case+".npz"])):
            (TARGET/collection).mkdir(exist_ok=True)
            for name in files:
                shutil.copyfile(MAIN/collection/name,TARGET/collection/name)
    (TARGET/"CASES_AND_MASKS.json").write_text(json.dumps(cases,indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
