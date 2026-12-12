"""Pack online data with an explicit allow-list. Run from Inv_SLAM."""
from pathlib import Path
import zipfile
P=Path(__file__).resolve().parent
S=P.parent.name
dest=Path('.artifacts')/S/'private'
dest.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(dest/'B.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for k in ('common','run','physical','modes'):
        f=P/f'{k}.py'
        if f.exists():z.write(f,f.relative_to(P.parents[2]))
    for name in ('port_maxwell_vvna_strong_controls_20261210','port_maxwell_highq_parasitic_20261209',
                 'port_maxwell_parasitic_ceiling_break_20261209','port_maxwell_vector_20261206'):
        for f in (Path('research')/name).glob('*.py'):
            if 'score' not in f.name:z.write(f)
    for geo in ('closed_modal','near'):
        for file in ('contract.json','legal.npz'):
            z.write(Path('.artifacts')/'port_maxwell_highq_parasitic_20261209'/geo/file)
