"""Noise replications. Never pooled as independent materials."""
from score import *
def main():
    route=read('E')
    arms=['baseline','mobile']
    for i in range(1,4):
        band='N'+str(i)
        dump(DATA/('candidates_'+band+'.json'),{k:route[k] for k in arms})
        run(band,arms,6,5,[1.],150,seed=6121206+i)
        tag='n5_r1_l150_main'
        table(DATA/f'summary_{band}_6_{tag}.csv',one_group(band,arms,6,tag))
if __name__=='__main__':main()
