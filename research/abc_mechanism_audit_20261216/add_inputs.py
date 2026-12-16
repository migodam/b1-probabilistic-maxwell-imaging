from freeze_inputs import *
names=list((A/'data/offline').glob('Y??.npz'))
assert len(names)==6
rows=[]
for row in csv.DictReader((C/'evidence/observations.csv').open()):
    if re.fullmatch('c4_vertical_f(1|2p5|4)_(wall|shift|slot)__(noisy|clean)',row['observation_id']):
        p=cc/'em3d'/row['path']
        names += [p,p.parents[1]/'truth'/p.name]
        rows.append(dict(part='C2-G3',**row,source=str(p.relative_to(R))))
assert len(rows)==18
put(D/'added_observations.csv',rows)
put(D/'added_inputs.csv',[dict(file=str(x.relative_to(R)),bytes=x.stat().st_size,blake2b_128=digest(x)) for x in sorted(set(names))])
