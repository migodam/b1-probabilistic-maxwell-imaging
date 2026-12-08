"""Render the Chinese benchmark report and rebased local figure links."""
from pathlib import Path

from markdown_it import MarkdownIt


HERE = Path(__file__).resolve().parent


def render(name, target, title):
    converter = MarkdownIt("default", {"html": True}).enable("table")
    def open_table(tokens,index,options,env):
        return '<div class="scroll">'+converter.renderer.renderToken(tokens,index,options,env)

    def close_table(tokens,index,options,env):
        return '</table></div>\n'

    converter.renderer.rules.update(table_open=open_table, table_close=close_table)
    html = converter.render((HERE/name).read_text())
    document = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<title>{title}</title><link rel="stylesheet" href="report.css">'
                '<main>'+html+'</main></html>\n')
    (HERE/target).write_text(document)


if __name__ == "__main__":
    render("REPORT_ZH.md","index.html","Paper 2 三维 Maxwell 逆散射统一对照")
    render("REPRODUCE_ZH.md","handoff.html","Paper 2 复算与交接")
