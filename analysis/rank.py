"""Profile and certify the smallest tolerance that can change a screening list."""
import numpy as np,pandas as pd,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
p=Path('results')
def allocation(s,k):
 s=np.round(s,9)
 c=np.sort(s)[-k];a=(s>c);tie=(s==c)
 return a+tie*(k-a.sum())/tie.sum()
def critical(score,z,k):
 ix=np.argsort(-score,kind='stable');a=ix[:k];b=ix[k:]
 gap=score[a,None]-score[b]
 dz=np.abs(z[a,None]-z[b])
 possible=dz>0
 if (gap==0).any() and np.any((gap==0)&possible):return 0.
 return np.min(gap[possible]/dz[possible]) if possible.any() else np.inf
cert=[];agg=[];places=[]
for h in [1,3]:
 d=pd.read_csv(p/f'SA{h}.csv',parse_dates=['date'])
 train=d.date<=pd.Timestamp('2020-01-01')-pd.DateOffset(months=h)
 for mod in ['D','B']:
  z=d.z[train].to_numpy();r=(d.target-d[mod])[train].to_numpy()
  a=np.mean(z*z);b=(z@r)/(z@z);ell=np.mean((r-b*z)**2)
  for k in [3,5,10]:
   for date,row in d[d.date>='2020-01-01'].groupby('date'):
    x=row[mod].values;z=row.z.values;y=row.target.values
    mid=x+b*z
    rad=critical(mid,z,k)
    eps=rad**2*a/ell
    for tol in [.0001,.001,.01]:
     s=np.sqrt(tol*ell/a)
     left=allocation(mid-s*z,k);right=allocation(mid+s*z,k)
     dif=np.abs(left-right).sum()/2
     assert (dif>1e-8)==(eps<tol),(h,mod,k,date,eps,tol,dif)
     aL=left@y/k;aH=right@y/k;perfect=allocation(y,k)@y/k
     agg.append([h,mod,k,date,tol,100*eps,dif,aL,aH,perfect,aL-aH,b,s,b-s,b+s,np.mean((mid-s*z-y)**2),np.mean((mid+s*z-y)**2),np.mean((mid-y)**2)])
     if tol==.001 and k==5:
      for st,l,u,yy in zip(row.state,left,right,y):places.append([h,mod,date,st,l,u,yy])
    cert.append([h,mod,k,date,100*eps,np.sort(mid)[-k]-np.sort(mid)[-k-1]])
c=pd.DataFrame(cert,columns=['h','base','k','date','epsilon_percent','cut_margin'])
s=pd.DataFrame(agg,columns=['h','base','k','date','tol','epsilon_percent','changed','case_L','case_H','oracle','gap','beta','q','bL','bH','mse_L','mse_H','mse_mid'])
a=pd.DataFrame(places,columns=['h','base','date','state','L','H','outcome'])
for nm,t in [('radii',c),('rank',s),('slots',a)]:t.to_csv(p/(nm+'.csv'),index=False)
s['sw']=s.changed>1e-8;s['absgap']=abs(s.gap)
print(s.query('k==5 and tol==.001').groupby(['h','base']).agg({'sw':'sum','changed':'mean','case_L':'mean','case_H':'mean','absgap':'mean','oracle':'mean','bL':'mean','bH':'mean','mse_L':lambda x:np.mean(x)**.5,'mse_H':lambda x:np.mean(x)**.5,'mse_mid':lambda x:np.mean(x)**.5}).round(6).to_string())
print(c.query("k==5").groupby(['h','base']).epsilon_percent.quantile([.25,.50,.75]))
print(s.query('h==1 and tol==.001').groupby(['base','k']).sw.sum())
print(s.query("h==1 and k==5").groupby(['base','tol']).sw.sum())
print(s.query("h==1 and k==5 and tol==.001").groupby(["base",s.date.dt.year]).sw.sum())
print(s.query("h==1 and k==5 and tol==.001 and base=='D'").iloc[0])

