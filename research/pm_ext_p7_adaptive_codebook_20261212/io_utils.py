import csv, numpy as np
from pathlib import Path
def save(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    Path(path).parent.mkdir(exist_ok=True,parents=True)
    with open(path,'w',newline='',encoding='utf8') as handle:
        wr=csv.DictWriter(handle,fieldnames=fields,lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
def read(path):
    def val(x):
        if x in ('True','False'):return x=='True'
        try:return float(x)
        except ValueError:return x
    with open(path,encoding='utf8') as f:
        return [{k:val(v) for k,v in r.items()} for r in csv.DictReader(f)]
def up(x):
    return x.repeat(2,0).repeat(2,1).repeat(2,2)
def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))
