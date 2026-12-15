"""Blind input paths. No specimen dependency."""
from pathlib import Path
D=Path(__file__).resolve().parent
FOLD=D/'data'
TAGS=['long','ideal','phase1','phase2','phase5','edge02','edge05','cu','surf300','strip','combo','yee']
def pool(tag):return 'E' if tag in ('long','twin') else ('Y' if tag in ('yee','y60','yie') else 'H')
def modes(tag):return ['base'] if tag in ('long','twin') else ['cal'] if tag in ('yee','y60','yie') else ['raw','cal']
def arms(tag):return ['DBIM','Reverse','Frozen']+(['SDBIM'] if tag in ('yee','y60','yie') else [])+['VPD','Probe']
def cases(tag):
    for b in ('II','III'):
        for c in modes(tag):
            for r in (0,1):
                yield f'{tag}_{b}_{c}_{r}'
def obs(key):return FOLD/'train'/(key+'.npz')
def fit(key,m):return FOLD/'fit'/(key+'_'+m+'.npz')
def offline(tag,i):return FOLD/'offline'/f'{tag}_{i:02d}.npz'
def source(tag,i):
    g=pool(tag)
    a='ideal' if tag.startswith('phase') else tag
    k='walls' if a in ['cu','surf300'] else 'strip' if a in ['strip','combo'] else 'ideal'
    if tag=='y60':return FOLD/'yee'/f'Y{i:02d}_60.npz'
    return FOLD/'yee'/f'Y{i:02d}.npz' if tag=='yee' else FOLD/k/f'{a}_{g}{i:02d}.npz'
def iid(tag,i):return f'{pool(tag)}{i:02d}'
def oid(tag,b,i):return f'a16_{iid(tag,i)}_{tag}_{b}'
