"""Render the report in the existing research repository's page style."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.with_name("port_maxwell_highq_parasitic_20261209") / "render_site.py"
spec = importlib.util.spec_from_file_location("port_report_pages", SOURCE)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
renderer.PAGES = {
    "REPORT_ZH.md": ("index.html", "三维多频反演"),
    "FREEZE_ZH.md": ("protocol.html", "实验合同"),
    "HANDOFF_ZH.md": ("handoff.html", "数据与复算"),
}

if __name__ == "__main__":
    renderer.render(HERE)
