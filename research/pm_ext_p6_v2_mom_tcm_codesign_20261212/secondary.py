"""Post-registration matched hardware controls for the independent replications."""
from score import *
def main():
    route=read('E')
    for i in range(1,4):
        band='N'+str(i)
        # Only add entries to the configuration file once the primary paired job
        # is complete. Use a separate manifest for the other two arms.
        b='P'+str(i)
        arms=['original','combined']
        dump(DATA/('candidates_'+b+'.json'),dict(baseline=route['baseline'],**{k:route[k] for k in arms}))
        run(b,arms,6,5,[1.],150,seed=6121206+i)
        tag='n5_r1_l150_main'
        if (ident(band,'baseline',6)/(tag+'_scores.csv')).exists():
            table(DATA/f'summary_{b}_6_{tag}.csv',one_group(b,['baseline']+arms,6,tag))
if __name__=='__main__':main()
