"""Register the solver and the archived Virtual VNA likelihood contract."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("port_maxwell_highq_parasitic_20261209")))

from register import append_rows

ROUTE = f"research/{HERE.name}"
MARKER = "<!-- PORT_MAXWELL_VVNA_STRONG_CONTROLS_20261210 -->"


def append_section(file, title, paragraph):
    if MARKER not in file.read_text():
        with file.open("a") as target:
            target.write(f"\n\n{MARKER}\n\n## {title}\n\n{paragraph}\n")


def register(repository):
    base = repository / "research" / "experiment_handbook"
    paths = {
        "estimator": f"{ROUTE}/estimators.py", "mechanism": f"{ROUTE}/mechanism.py", "score": f"{ROUTE}/score.py",
    }
    append_rows(base / "OPERATORS.csv", [
        ["pm_vvna_passive_fisher_20261210", "estimators.py、campaign.py", "同机单线程 CPU",
         "三态加载原波、互易无源 Cayley、SVD 后精确／阻尼 Fisher 白化",
         "12 s 采集、12 s 计算、全波材料反演、实际评估次数和双留出",
         paths["estimator"], paths["estimator"]],
        ["pm_vvna_passivity_profile_20261210", "mechanism.py、score.py", "同机单线程 CPU",
         "原波似然、无源边界与全矩阵 Maxwell 投影",
         "同一冻结测量、合法复波曲率与全 S 传递误差", paths["mechanism"], paths["mechanism"]],
    ], "operator")
    relative = f"../{HERE.name}"
    append_section(base / "README.md", "无源 Virtual VNA 的强两阶段对照",
                   "复用 pm_highq_parasitic_20261209_closed_modal 和 pm_highq_parasitic_20261209_near 的 "
                   f"4 主动口、20 码观测。 [报告]({relative}/index.html) · [复算]({relative}/handoff.html)")
    append_section(base / "OPERATORS_ZH.md", "无源互易网络与局部 Fisher 白化",
                   "两阶段加入带解析切线的被动 Cayley、符号锚定、截断和阻尼协方差，使用原 Maxwell 材料盒与双留出。 "
                   f"[推导]({relative}/methods.html) · [复算]({relative}/handoff.html)")
    append_section(base / "BASELINES_AND_ERRATA_ZH.md", "归档自由 S 的第二阶段已传递局部信息",
                   "父轮 Virtual VNA 的自由性位于第一阶段。第二阶段传入原波 Jacobian 的 Fisher 白化和残差的一阶投影。"
                   "比较新增协方差前须分别配对该实现、居中的 Fisher 目标和标量无权目标。 "
                   f"[配对证据]({relative}/index.html)")
    index = repository / "research" / "index.html"
    if index.is_file() and MARKER not in index.read_text():
        content = index.read_text()
        position = content.find("<section class=\"card\">")
        card = (f'{MARKER}<section class="card"><h2>无源 Virtual VNA 强对照</h2>'
                '<p>四主动口、20 个三态码和同一组三维物体。比较原波与局部 Fisher 两阶段反演。</p>'
                f'<p><a href="{HERE.name}/">中文报告</a> · '
                f'<a href="{HERE.name}/handoff.html">数据与源码</a></p></section>')
        if position < 0:
            raise ValueError("Research catalog card insertion point is missing")
        index.write_text(content[:position] + card + content[position:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    register(parser.parse_args().repository)
