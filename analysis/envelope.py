"""Enumerate interior rankings of the calibrated linear perturbation, including ties.
The tolerance grid is separate. This is the one declared operating point (0.1%, 5 places).
"""
from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent/'results'
par=pd.read_csv(p/'rank.csv').query('k==5 and tol==.001')
rows=[]
for h in [1,3]:
 df=pd.read_csv(p/f'SA{h}.csv')
 i,j=np.triu_indices(48,k=1)
 for m in ['D','B']:
  for date,dt in df[df.date>='2020-01-01'].groupby('date'):
   r=par.query('base==@m and h==@h and date==@date').iloc[0]
   u,z,y=[dt[k].values for k in [m,'z','target']]
   dz=z[i]-z[j]
   c=np.divide(u[j]-u[i],dz,out=np.full(len(j),np.inf),where=dz!=0)
   cut=np.unique(np.r_[r.bL,c[(r.bL<c)&(c<r.bH)],r.bH])
   b=np.sort(np.r_[cut,.5*(cut[:-1]+cut[1:])])
   score=np.round(u+b[:,None]*z,9)
   top=np.partition(score,-5,axis=1)[:,[-5]]
   full=(score>top);eq=(score==top)
   a=full+eq*((5-full.sum(1,keepdims=True))/eq.sum(1,keepdims=True))
   assert np.allclose(a.sum(1),5)
   val=(a*y).sum(1)/5
   ends=abs(r.gap)
   span=val.max()-val.min()
   assert np.isclose(ends,abs(val[0]-val[-1]))
   rows.append([h,m,date,len(cut)-2,ends,val.min(),val.max(),span,span>ends+1e-8,span>=.1-1.e-8])
t=pd.DataFrame(rows,columns=['h','base','date','crossings','endgap','minval','maxval','span','larger','at_least_point1'])
t.to_csv(p/'interior.csv',index=False)
t['ep_large']=t.endgap>=.1-1.e-8
print(t.groupby(['h','base']).agg({'endgap':'mean','span':'mean','larger':'sum','ep_large':'sum','at_least_point1':'sum'}))
print(t.iloc[7].to_dict())

