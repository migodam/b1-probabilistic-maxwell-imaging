"""Restore the original seven tables and correct the rounding of one wave score."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "report_for_prof_chen" / "port_maxwell_active_calibration_report.tex"
TABLE = re.compile(r"\\begin\{table(\*?)\}.*?\\end\{table\1\}", flags=re.S)
LABELS = {
    "tab:state_hierarchy": "table_i_protocols",
    "tab:regimes": "table_ii_regimes",
    "tab:cold": "table_iii_initialization",
    "tab:imaging_8port": "table_iv_eight_port",
    "tab:w2_matrix": "table_v_classical",
    "tab:dbim_ablation": "table_vi_austria",
    "tab:w3_learning": "table_vii_learning",
}
PUBLISHED_EDIT = {
    "Front-End Contract": "RF calibration and field model",
    "Six-Arm Fixture Schedule Ablation for Native": "Six calibration-update schedules for Native",
    "Fixture Schedule (Same Austria Waves)": "RF update schedule",
    r"Prop.~\ref{prop:broadband}": r"Appendix~\ref{app:five}",
    "Robust, broadband, physically realizable sufficient construction": "Broadband sufficient construction with characterized states",
    "with optimal discrete sign-branch separation.": "with maximum squared-weight cut under the stated conductance constraint.",
    "S4: Contraction (CIE/NIE)": "S4: NIE/CIE adaptation",
}

if __name__ == "__main__":
    seen = set()
    for item in TABLE.finditer(SOURCE.read_text()):
        content = item[0]
        label, = re.findall(r"\\label\{([^}]+)\}", content)
        for old, new in PUBLISHED_EDIT.items():
            content = content.replace(old, new)
        assert re.findall(r"\d+", content) == re.findall(r"\d+", item[0]), label
        if label == "tab:dbim_ablation":
            results = ROOT.parent / "w2_classical_graft" / "dbim_fixture_ablation.json"
            row = json.loads(results.read_text())["rows"]["pm2_001__nom"]["joint"]
            score = row["holdout_raw_increment_relative_clean"]
            assert content.count(r"73.8\%") == 1
            content = content.replace(r"73.8\%", f"{100*score:.1f}" + r"\%")
        (ROOT / "manuscript" / (LABELS[label]+".tex")).write_text(content+"\n")
        seen.add(label)
    assert seen == LABELS.keys()
