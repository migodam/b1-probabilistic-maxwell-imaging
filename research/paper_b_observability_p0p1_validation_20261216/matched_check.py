from check_charge import *
if __name__=='__main__':
    rows=cb.csvread(DATA/'charge_derivatives.csv')
    for n in ['S1','S2']:
        if any(r['layout']==n and r['solver']=='C2r' for r in rows):continue
        row=finite(n,'C2r')
        print(row,flush=True);rows.append(row)
    assert len(rows)==8
    record('charge_derivatives.csv',rows)
