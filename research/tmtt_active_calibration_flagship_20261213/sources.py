"""Public VNA traces, native samples only. No interpolation or conjugation."""
from engine import *
from touchstone_io import read_s,cascade_s,deembed_s,blocks
from types import FunctionType
import circuit_twin as ct
from zipfile import ZipFile
import urllib.request
REV='e21e2fe218b7cc61dca85f3897a945711118389d'
BASE='https://raw.githubusercontent.com/jankae/LibreVNA/'+REV+'/Documentation/Measurements/'
LIBRE={'VAT6':'Mini-circuits_VAT-6+.s2p','VAT10':'Mini-circuits_VAT-10+.s2p','Murata':'Murata_RF1419D.s2p'}
MEASURED=(*LIBRE,'NPL','NIST')
def obtain():
    folder=O/'raw';folder.mkdir(exist_ok=True)
    old=ROOT/'.artifacts'/P.name/'edge/raw'
    for name in [*LIBRE.values(),'Table6c27.txt','Notes_and_Licence.txt','repeatability.zip']:
        if name=='repeatability.zip' and (folder/'T0_S0_I0.s2p').exists():continue
        dest=folder/name
        if dest.exists() or (old/name).exists():continue
        url=BASE+name if name in LIBRE.values() else ('https://data.nist.gov/od/ds/ark:/88434/mds2-4091/uncertainty/repeatability.zip' if name.endswith('.zip') else 'https://raw.githubusercontent.com/scikit-rf/scikit-rf/9c615782a0489d0fdff28cf083d0dc99b9f64217/skrf/tests/qfactor_data/'+name)
        urllib.request.urlretrieve(url,dest)
def record(key):
    folder=O/'raw';old=ROOT/'.artifacts'/P.name/'edge/raw'
    def loc(k):return folder/k if (folder/k).exists() else old/k
    if key in LIBRE:
        f,s=read_s(loc(LIBRE[key]),2)
        if key.startswith('VAT'):
            ok=(f>=5e8)&(f<=4e9);f,s=f[ok],s[ok]
    elif key=='NPL':
        z=np.loadtxt(loc('Table6c27.txt'),comments='%')
        f=z[:,0]*1e9;s=np.zeros((len(f),2,2),complex);s[:,0,0]=z[:,1]+1j*z[:,2]
    elif key=='NIST':
        p=folder/'T0_S0_I0.s2p'
        if not p.exists():
            with ZipFile(loc('repeatability.zip')) as archive:
                p.write_bytes(archive.read('T0_S0/myTestData_T_0_S_0_Iter_0.s2p'))
        f,s=read_s(p,2)
    elif key.startswith('EM'):
        with np.load(O/'em/ports.npz') as z:f,s=z['f'],z['filter1.0']
    else:raise KeyError(key)
    return f,s
def sample(f,key):
    if key=='NPL':return np.arange(0,len(f),2)
    return np.rint(np.linspace(0,len(f)-1,141)).astype(int)
def fixture(f,n,online,*,cap=.5,contact=0.,iso=42.,pad=0.,parallel=0.):
    impedance=3.3+1/(2j*np.pi*f*cap*1e-12)
    if contact:
        ns=vars(ct)|{'R_WITNESS':impedance}
        exec(board_api.contact_board_factory(),ns)
        model=ns['make_board']
        kwargs=dict(contact_a=contact,contact_b=contact)
    else:
        factory=ct.make_board
        model=FunctionType(factory.__code__,vars(ct)|{'R_WITNESS':impedance},factory.__name__,factory.__defaults__,factory.__closure__)
        kwargs={}
    corner=ct.Corner(isolation_db=iso,pad_ff=100*(1+pad))
    result={}
    for j,k in enumerate((*STATES,'series','series_witness')):
        result[k]=model(f,n,k,corner,seed=17*j,jump='cap' if online else '',witness=True,**kwargs)
        # A separate nominal 0.5 pF shunt family switched with both scalar standards.
        if parallel is not None and k in ('g','two_g'):
            result[k][:,:n,:n]+=2j*np.pi*f[:,None,None]*.5e-12*50*(1+parallel)*(1 if k=='g' else 2)*np.eye(n)
    return result
def bw(f,fx):
    f0,f1=fx[[0,-1]];a=(4*f1-.5*f0)/(f1*f1-f0*f0);b=f0*(a*f0-.5)
    return a*f-b/f
def fullbank(f,n,online,**kwargs):
    return fixture(f,n,online,parallel=None,**kwargs)
def wires(key,f,ids):
    if key=='EM-bent':
        return np.load(O/'em/ports.npz')['feed1.0'][ids]
    return board_api.feed(f,2,2)
if __name__=='__main__':obtain()
