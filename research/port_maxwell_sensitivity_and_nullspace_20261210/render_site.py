"""Render the local research report, contract, handoff, and independent review."""

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "port_maxwell_highq_parasitic_20261209" / "render_site.py"


def main():
    spec = importlib.util.spec_from_file_location("port_maxwell_highq_report_renderer", PARENT)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.PAGES = {
        "REPORT_ZH.md": ("index.html", "开关相位公差与 216 体素的单频可辨识性"),
        "PROTOCOL_ZH.md": ("protocol.html", "实验合同"),
        "HANDOFF_ZH.md": ("handoff.html", "逐件数据与复现"),
        "REVIEW_ASTRA_ZH.md": ("review.html", "独立科研复核"),
    }
    renderer.render(HERE)


if __name__ == "__main__":
    main()
