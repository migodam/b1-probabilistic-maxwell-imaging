"""Re-render direct controls with the common tables and scales after the seal."""
from direct import *
sys.path.insert(0,str(folder.parent))
import plot,tables
if __name__=='__main__':
    assert read_json(HERE/'verification.json')['count']==NPOINTS
    assert plot.HERE==tables.HERE==HERE and plot.order==ARMS
    pairs={(r['object_id'],r['arm']):r for r in plot.csvrows(HERE/'scores.csv')}
    tables.make()
    plot.paired(pairs)
    plot.increments()
    plot.materials(pairs)
