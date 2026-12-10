"""Use the existing report renderer and stylesheet for this study."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("port_maxwell_highq_parasitic_20261209")))

import render_site

render_site.PAGES = {
    "REPORT_ZH.md": ("index.html", "无源 Virtual VNA 与三维原波直反演"),
    "METHODS_ZH.md": ("methods.html", "无源约束与似然推导"),
    "AUDIT_ZH.md": ("audit.html", "独立核验"),
    "PROTOCOL_ZH.md": ("protocol.html", "冻结设计"),
    "HANDOFF_ZH.md": ("handoff.html", "数据与复算"),
}

if __name__ == "__main__":
    render_site.render(HERE)
