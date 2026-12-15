"""Post-hoc Paper A check. No new noise, material labels or acquisitions in the solver."""
import sys
import numpy as np
import compare,readout
from pathlib import Path
A=compare.A
OUT=A/'challenge'
label='extra'
cases={'currents':(list(range(6)),['SDBIM','CIE']),
       'four':([0,3,4,5],['Reverse','Frozen','VPD','Hop','DBIM'])}
for j in range(1,5):
    # Distances in integer units of .005 f110, ties to lower tone.
    cases['first%d'%(j+1)]=(sorted(range(6),key=lambda v:(abs(v-j),v)),['Hop'])
original=readout.records
def bind(key):
    ix,methods=cases[key]
    where=OUT/key
    where.mkdir(parents=True,exist_ok=True)
    compare.ARMS[label]=methods
    compare.BATCHES[label]=2
    compare.A=readout.A=where
    def packet(tag,b):return where/('input%d.npz'%b)
    def records(tag,b):
        items,truth,ids,family=original('bands',b+2)
        return items,[{k:v[ix+[6]] if k in ('T','T0','f') else v for k,v in p.items()} for p in truth],ids,family
    # Original reader resolves its vault relative to the original module A.
    from types import FunctionType
    original=FunctionType(readout.original_records.__code__,{**vars(readout),'A':A})
    compare.packet=readout.packet=packet
    readout.records=records
    return ix,packet
readout.original_records=original
def run(mode):
    for key in cases:
        ix,packet=bind(key)
        print(key,[j+1 for j in ix],flush=True)
        if mode=='fit':
            for b in range(2):
                with np.load(A/'obs_bands'/('b%02d.npz'%(b+2))) as r:
                    np.savez_compressed(packet(label,b),S=r['S'][:,ix],f=r['f'][ix],q=r['q'],snr=r['snr'])
            compare.main(label)
        else:
            readout.grade(label)
            import csv
            p=readout.A/'grade_extra'/'results.csv'
            rows=list(csv.DictReader(p.open()))
            for r in rows:
                r.update(band=2,selection=key,tones=''.join(str(j+1) for j in ix))
            readout.save_csv(p,rows)
if __name__=='__main__':run(sys.argv[1])
