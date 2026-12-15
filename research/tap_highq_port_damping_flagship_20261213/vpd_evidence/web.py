"""Reuse B1 site's study renderer and math styles, with local navigation for this supplement."""
from pathlib import Path
import sys,html,re
z=Path(__file__).resolve().parent
sys.path.insert(0,str(z.parent))
import render as site
def main():
    tabs=[
      ('REPORT','结论','index'),('REVIEW','评议整理','review'),('THEORY','理论','theory'),
      ('DESIGN','设计','design'),('BASIN','双球','basin'),('YEE','独立差分','yee'),
      ('SUBSPACE','电流对照','subspace'),('RESOLUTION','网格','resolution'),('HANDOFF','复算','handoff')]
    for src,title,slug in tabs:
        md=z/(src+'_ZH.md');path=z/(slug+'.html')
        site.PAGES[str(md.relative_to(site.ROOT))]=(str(path.relative_to(site.ROOT)),title)
    for src,title,slug in tabs:
        md=z/(src+'_ZH.md');path=z/(slug+'.html')
        heading=md.read_text().splitlines()[0].lstrip('# ')
        site.render(md,path,html.escape(heading))
        bar=''.join(f'<a href="{name}.html"'+(' aria-current="page"' if name==slug else '')+'>'+text+'</a>' for _,text,name in tabs)
        bar+='<a href="landscape.html">选初值看轨迹 ↗</a><a href="sections.html">三频带切片 ↗</a>'
        text=re.sub(r'<nav>.*?</nav>',lambda m:'<nav>'+bar+'</nav>',path.read_text(),flags=re.S)
        text=text.replace('Pillar 3　/　2026-12-13','<a href="../">Pillar 3</a>　/　Paper A')
        text=text.replace('href="../handoff.html"','href="handoff.html"')
        text=text.replace('min-width:min(660px,100%)','min-width:max-content')
        text=text.replace('th,td{','th,td{max-width:38ch;')
        path.write_text(text)
if __name__=='__main__':main()
