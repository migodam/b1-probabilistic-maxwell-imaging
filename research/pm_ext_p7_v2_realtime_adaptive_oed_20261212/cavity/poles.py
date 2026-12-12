"""Check loaded poles using the same 100-density model as acquisition (parent audit used 65)."""
from common import *
from geometry_scan import certified_loaded_pole
from geometry import Geometry, selection_parameters
def run(work):
    t=perf_counter()
    g=Geometry(**selection_parameters(CONFIG['geometry_config']))
    result=dict(modal_density=g.modal_feed_density,tuner_density=g.tuner_modal_density,rows=[])
    for mode in ((1,0,1),(1,1,0),(0,1,1)):
        row=certified_loaded_pole(g,mode)
        assert row['exact_matched_ports_loaded_q'] and row['normalized_full_impedance_pole_witness']<1e-8
        result['rows'].append(row)
        progress(str(row['exact_matched_ports_loaded_q']))
    result['seconds']=perf_counter()-t
    write_json(work/'poles.json',result)
if __name__=='__main__':run(WORK if len(sys.argv)==1 else Path(sys.argv[1]))
