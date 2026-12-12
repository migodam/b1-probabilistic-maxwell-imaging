"""Two separate measurement and label packets, both gated by the complete primary seal."""
from packet import *
import csv,datetime
A=['A','X','L','V']
PREFIX=['A2','X2','L2','V2','C2']
def guard(kind):
    from seal_batch import verify
    state,batch=verify()
    assert len(batch)==149 and state['step']==3
    if kind=='project':
        q=json.loads((Z/'evidence/suggestion_seal.json').read_text())
        assert q['complete'] and q['records']==216
def layout():
    from contract import TARGETS
    for case in range(24):
        i=(case//2)%6;g='old' if case<12 else 'trans'
        name=TARGETS[i] if case<12 else f'trans{i:02}'
        yield case,g,i,name,[70,80][case%2]
def make_diagnostic(path,kind):
    guard(kind)
    front=[U/k for k in ['inversion.py','lm.py','lift.py','krylov.py','gpu.py','sensitivity.py','ports.py','prior.py',
                  'cell/neural.py','cell/__init__.py','phase_prior/guide.py','phase_prior/__init__.py','refinement/prefix.py',
                  'refinement/solver.py','native/physical.py','denoise/anchor.py','localfield/execute.py','localfield/active.py',
                  'localfield/fixture_bank.py','localfield/fast.py','localfield/online.py','visible_prior/__init__.py','visible_prior/model.py']]
    front+=[H/'contract.py',H/'physics.py',P/'rf.py',F/'refine/kernel3.py',L/'design.py',L/'network.py',
            Z/'trace_input.py',Z/'metric.py',Z/'offline_kernel.py']
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as dest:
        for z in front:dest.write(z,z.relative_to(ROOT))
        add(dest,S/'legal/design.npz',['frequency_ghz','hold_frequency_ghz','gamma','background_s','n','n_truth'])
        for case,group,i,name,snr in layout():
            d={};ref=None
            for arm in A:
                p=K/'results'/group/f'{group}{i:02d}_{snr}_{arm}.npz'
                with np.load(p,allow_pickle=False) as a:
                    d[arm]=a['learned'].reshape(-1)
                    cmp=[a[k] for k in ['input','base_material','frozen','proposal']]
                    if ref is None:ref=cmp
                    else:assert all(np.array_equal(q,b) for q,b in zip(ref,cmp))
                    if kind=='project' and arm=='A':
                        d.update(h=a['frozen'],x=a['base_material'],sigma=float(json.loads(p.with_suffix('.json').read_text())['sigma']))
                        src=S if group=='old' else J/'transfer_panel'
                        with np.load(src/f'vault/{name}.npz') as v:d['gt']=v['x_fine']
            if kind=='forecast':
                for tag in PREFIX:
                    p=K/'results'/group/f'{group}{i:02d}_{snr}_{tag[0]}.npz'
                    with np.load(p,allow_pickle=False) as a:
                        assert len(a['last_history'])==(3 if tag=='V2' else 4)
                        d[tag]=a['last_history'][2].ravel()
                        if tag=='V2':assert np.array_equal(d[tag],a['end_material'].ravel())
            assert set(d)==set(A+(PREFIX if kind=='forecast' else ['h','x','sigma','gt']))
            buf=io.BytesIO()
            np.savez(buf,**d)
            dest.writestr(f'payload/{case:02d}.npz',buf.getvalue())
    print(kind,'prepared',path.stat().st_size)
def save(path,kind):
    guard(kind)
    target=K/kind
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as bundle:
        for k in bundle.namelist():
            assert k in ['cost.json','audit.csv'] or re.fullmatch('arrays/[0-9]{2}(_([AXLV]|[AXLVC]2))?[.]npz',k)
            f=target/k
            f.parent.mkdir(exist_ok=True)
            if f.exists():assert f.read_bytes()==bundle.read(k)
            else:f.write_bytes(bundle.read(k))
    check(kind)
def check(kind):
    guard(kind)
    target=K/kind
    rows=list(csv.DictReader((target/'audit.csv').open()))
    cost=json.loads((target/'cost.json').read_text())
    assert cost['rows']==len(rows)==(216 if kind=='forecast' else 120)
    assert cost['wall_s']>0.
    for i in range(24):
        pool=[q for q in rows if int(q['case'])==i]
        assert [z['arm'] for z in pool]==(A+PREFIX if kind=='forecast' else ['h']+A)
        if kind=='forecast':
            for z in pool:
                if z['status']!='ok':
                    assert z['status']=='field_failure'
                    continue
                assert float(z['readout_error'])<=1.e-5 and float(z['fit_replay_diff'])<1.e-6
                with np.load(target/f"arrays/{i:02d}_{z['arm']}.npz") as a:
                    for k,shape in [('h1',(4,24,2,4)),('h2',(24,4,4)),('fit',(4,24,4,4))]:
                        assert a[k].shape==shape and np.iscomplexobj(a[k]) and np.isfinite(a[k]).all()
        else:
            with np.load(target/f'arrays/{i:02d}.npz') as a:
                for j,z in enumerate(pool):
                    for k in ['low_before','low_after','direct','transfer','independent']:
                        assert np.isclose(np.linalg.norm(a[k][:,j]),float(z[k]),rtol=1.e-9,atol=1.e-12)
                    assert float(z['normal'])<1.e-5 and float(z['pde'])<1.e-5
                for key in ['direct','transfer']:
                    p=a[key+'_ports']
                    assert p.shape==(240,5) and np.iscomplexobj(p)
                    assert np.allclose((p.T.conj()@p).real,a[key].T@a[key],atol=1.e-10,rtol=1.e-9)
                assert np.linalg.norm(a['transfer']-a['independent'])<1e-5*np.linalg.norm(a['transfer'])
    if kind=='forecast':
        entry=dict(complete=True,records=len(rows),networks=96,prefixes=120,numerical_failure=sum(t['status']!='ok' for t in rows),
                   sealed=datetime.datetime.now(datetime.timezone.utc).isoformat())
        f=Z/'evidence/suggestion_seal.json'
        if not f.is_file():f.write_text(json.dumps(entry,indent=2)+'\n')
        else:assert dict(json.loads(f.read_text()),sealed=entry['sealed'])==entry
    for k in ('cost.json','audit.csv'):
        (Z/'evidence'/(kind+'_'+k)).write_bytes((target/k).read_bytes())
    print('independently checked',kind,len(rows))
if __name__=='__main__':
    act,kind,*rest=sys.argv[1:]
    assert kind in ('forecast','project')
    if act=='review':check(kind)
    elif act=='make':make_diagnostic(Path(rest[0]),kind)
    elif act=='receive':save(Path(rest[0]),kind)
    else:raise ValueError(act)
