"""Produce a per-month audit trail for the continuous crossing in Equation 6.
Run after the main replay. The direction tag refers to a move from b*.
If multiple pairs simultaneously achieve the threshold, all rows are kept.
"""
from pathlib import Path
import numpy as np
import pandas as pd
d=Path(__file__).resolve().parent/'results'
r=pd.read_csv(d/'rank.csv')
out=[]
for h in (1,3):
    f=pd.read_csv(d/('SA%d.csv'%h))
    begin='2019-12-01' if h==1 else '2019-10-01'
    cal=f[f.date<=begin]
    for m in ('D','B'):
        u=cal.target.values-cal[m].values
        w=cal.z.values
        b=(u@w)/(w@w)
        A=np.mean(w*w)
        loss=np.mean((u-b*w)**2)
        for month,df in f[f.date>='2020-01-01'].groupby('date'):
            z=df.z.values
            central=df[m].values+b*z
            names=df.state.to_numpy()
            for k in (3,5,10):
                mark=np.sort(central)[-k]
                is_high=central>mark
                tied=central==mark
                weights=is_high+tied*((k-is_high.sum())/tied.sum())
                pairs=[]
                for i in np.flatnonzero(weights>0):
                    for j in np.flatnonzero(weights<1):
                        if z[i]==z[j]:continue
                        shift=(central[i]-central[j])/(z[j]-z[i])
                        pairs.append((abs(shift),shift,i,j))
                first=min(q[0] for q in pairs)
                ep=100*A*first**2/loss
                stored=r[(r.h==h)&(r.base==m)&(r.date==month)&(r.k==k)]
                assert len(stored)==3
                np.testing.assert_allclose(ep,stored.epsilon_percent.to_numpy(),rtol=1e-6,atol=1.e-10)
                for q,shift,i,j in pairs:
                    if not np.isclose(q,first,rtol=1e-10,atol=1.e-13):continue
                    cutoff=central[i]+z[i]*shift
                    assert abs(cutoff-central[j]-z[j]*shift)<1.e-9
                    assert ((central+shift*z)>cutoff+1.e-9).sum()<k
                    out.append([h,m,k,month,names[i],names[j],b,b+shift,
                         'increase' if shift>0 else 'decrease' if shift<0 else 'initial tie',
                         ep,central[i]-central[j],z[i]-z[j],cutoff])
tab=pd.DataFrame(out,columns=['h','base','k','date','inside','outside','slope_at_minimum','slope_at_tie','direction','epsilon_percent','score_margin','exposure_difference','common_score'])
assert len(tab.groupby(['h','base','k','date']))==720
tab.to_csv(d/'boundary.csv',index=False)
print('Checked 720 critical budgets across 2 horizons, 2 baselines, 3 capacities and 60 target months.')
print('Number of tied pairs recorded',len(tab))
print(tab.query("date=='2020-07-01' and h==1 and base=='D' and k==5").to_string(index=False))

