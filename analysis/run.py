"""Rebuild all results from the frozen, public US state series.
Run in a fresh process. Times are months. States are equally weighted; percentage points throughout.
"""
import os
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import re,sys,json,hashlib,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parent
os.chdir(root)
out=Path('results');out.mkdir(exist_ok=True)
order='AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
groups=['CT ME MA NH RI VT','NJ NY PA','IL IN MI OH WI','IA KS MN MO NE ND SD','DE FL GA MD NC SC VA WV','AL KY MS TN','AR LA OK TX','AZ CO ID MT NV NM UT WY','CA OR WA']
div=np.array([next(i for i,g in enumerate(groups) if k in g.split()) for k in order])
N=len(order)
assert N==48==len(set(' '.join(groups).split()))
C=(np.ones((N,N))-np.eye(N))/(N-1)
D=(div[None,:]==div[:,None]).astype(float)-np.eye(N)
D/=D.sum(1)[:,None]
lines=Path('states48.gal').read_text().splitlines()
A=np.zeros_like(C)
for a,b in zip(lines[1::2],lines[2::2]):
 i,n=map(int,a.split());A[i,list(map(int,b.split()))]=1
 assert A[i].sum()==n
assert np.all(A==A.T) and not A.diagonal().any() and A.sum(1).min()>0
W=A/A.sum(1)[:,None]
print('edges',A.sum()/2,'degrees',A.sum(1).min(),A.sum(1).max())
graph=pd.DataFrame({'state':order,'division':div+1,'neighbors':[' '.join(order[j] for j in np.where(row)[0]) for row in A],'degree':A.sum(1).astype(int)})
graph.to_csv(out/'graph.csv',index=False)
years=np.arange(2005,2025)
B=499
def save(a,name):pd.DataFrame(a).to_csv(out/(name+'.csv'),index=False,float_format='%.13g')
def panel(suffix):
 xs=[]
 for st in order:
  key=st+suffix
  u=pd.read_csv('raw/'+key+'.csv',index_col=0,parse_dates=True)
  assert list(u)==[key] and u.index.is_unique
  xs.append(u[key])
 a=pd.concat(xs,axis=1).loc['1976-01-01':'2024-12-01']
 assert a.index.equals(pd.date_range('1976-01-01','2024-12-01',freq='MS')) and not a.isna().any().any() and (a>=0).all().all() and (a<=100).all().all()
 a.columns=order
 return a
def prepare(series,h):
 u=panel('UR' if series=='SA' else 'URN')
 if series=='NSA':u=u.diff(12)
 u=u.dropna()
 y=u.to_numpy()
 dx=np.diff(y,axis=0,prepend=np.nan)
 ix=np.arange(3,len(u)-h)
 x=dx[ix];y=y[ix+h]-y[ix];targets=u.index[ix+h]
 lag=np.stack([dx[ix-j] for j in range(3)],2)
 features=np.concatenate([np.ones((len(ix),N,1)),lag,C@lag,D@lag],2)
 return features.reshape(-1,10),x,y.reshape(-1),targets
def blocks(targets,h):
 for yr in years:
  lo,hi=(targets.year==yr).nonzero()[0][[0,-1]]
  # Last permissible training target is the first origin used for this target year.
  stop=(lo-h+1)*N
  assert targets[stop//N-1]==targets[lo]-pd.DateOffset(months=h)
  yield yr,stop,slice(lo*N,(hi+1)*N)
def proj(F,y):return np.linalg.lstsq(F,y,rcond=None)[0]
def score(e):return float(np.sqrt(np.mean(e**2)))
def profile(r,z):
 a=np.mean(z*z);b=np.mean(r*z)/a;minimum=np.mean((r-b*z)**2)
 return a,b,minimum,100*a*b*b/minimum
stats=[];cf=[];prof=[];fitlog=[];maps=[];boot=[];obs=[];swaps=[]
def variants():
 rng=np.random.default_rng(91287)
 for kind in ['free','within']:
  for _ in range(B):
   p=np.arange(N)
   if kind=='free':rng.shuffle(p)
   else:
    for k in range(9):
     j=np.where(div==k)[0];p[j]=rng.permutation(j)
   yield kind,p
def nullmap(F,x,y,times,h,pred):
 # Compare out-of-year, refitted forecasts. Matrix operations in batches limit memory.
 alt=list(variants())
 base=pred['D']
 for a in range(0,len(alt),25):
  part=alt[a:a+25]
  G=np.stack([W[np.ix_(p,p)] for _,p in part])
  z=(x[None,:,:]@G.transpose(0,2,1)).reshape(len(G),-1).T
  yp=[];yu=[]
  for yr,k,v in blocks(times,h):
   f=F[:k]
   c=np.linalg.solve(f.T@f,f.T@z[:k])
   d=z[:k]-f@c
   b=((y[:k]-f@proj(f,y[:k]))@d)/np.sum(d**2,axis=0)
   yp.append((z[v]-F[v]@c)*b)
   yu.append(y[v])
  eps=(np.concatenate(yu)-base)[:,None]-np.vstack(yp)
  for j,(kind,p) in enumerate(part):
   maps.append(dict(h=h,kind=kind,rep=a+j+1,rmse=score(eps[:,j]),mae=np.abs(eps[:,j]).mean(),order=' '.join(map(str,p))))
def evalrun(label,h,perm=False):
 F,x,y,T=prepare(label,h)
 Z=(x@W.T).ravel()
 predictions=[];resid=[];truth=[];calendar=[]; g=[]; statecoefs=[]
 for yr,k,v in blocks(T,h):
  yp={'P':np.zeros_like(y[v])}
  for name,d in [('L',4),('C',7),('D',10)]:
   f=F[:k,:d];coef=proj(f,y[:k])
   yp[name]=F[v,:d]@coef
  psi=proj(f,Z[:k]);dtrain=Z[:k]-f@psi
  beta=dtrain@(y[:k]-f@coef)/(dtrain@dtrain)
  orth=Z[v]-F[v]@psi
  yp['G']=yp['D']+beta*orth
  # unrestricted fit for the spatial coefficient, equals the orthogonalized form
  data=np.column_stack((F,Z));full=proj(data[:k],y[:k])
  assert np.allclose(full[-1],beta,atol=1e-10) and np.allclose(data[v]@full,yp['G'],atol=1e-10)
  simple=data[:,[0,1,2,3,4,5,6,10]]
  yp['S']=simple[v]@proj(simple[:k],y[:k])
  # Region-specific intercept/lag slopes and full pooling are separate benchmarks.
  yp['A']=np.stack([F[v][j::N,:4]@proj(F[:k][j::N,:4],y[:k][j::N]) for j in range(N)],axis=1).ravel()
  if label=='SA':
   for m,dcol in [('B',10),('BG',11)]:
    gb=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,learning_rate=.06,min_samples_leaf=50,l2_regularization=1,early_stopping=False,random_state=81)
    gb.fit(data[:k,:dcol],y[:k])
    yp[m]=gb.predict(data[v,:dcol])
  fitlog.append(dict(series=label,h=h,year=yr,last_train=str(T[k//N-1].date()),n_train=k,b=beta,common=full[4],division=full[7],train_sd=np.sqrt(np.mean(dtrain**2))))
  if h==1 and label=='SA':
   for i,st in enumerate(order):
    # Recipient i unchanged. Donor takes +0.5 pp and a non-neighbor in the same division takes -0.5 pp.
    for j in np.where(A[i]>0)[0]:
     for m in np.where((A[i]==0)&(div==div[j])&(np.arange(N)!=i))[0]:
      p=np.zeros(N);p[j]=.5;p[m]=-.5
      assert abs(D[i]@p)+abs(C[i]@p)+abs(p[i])<1.e-12
      change=beta*(W[i]@p)
      swaps.append([yr,st,order[j],order[m],change])
  predictions.append(pd.DataFrame(yp));truth.extend(y[v]);resid.extend(orth);calendar.extend(np.repeat(T[v.start//N:v.stop//N],N))
 df=pd.concat(predictions,ignore_index=True)
 pred={c:df[c].values.copy() for c in df}
 yt=np.asarray(truth);R=yt-pred['D'];z=np.array(resid);yrs=pd.DatetimeIndex(calendar).year.to_numpy()
 df.insert(0,'target',yt);df.insert(0,'z',z);df.insert(0,'state',np.tile(order,len(yt)//N));df.insert(0,'date',calendar)
 save(df,label+str(h))
 assert len(df)==11520
 for period,mask in [('all',yrs>0),('early',yrs<2020),('shock',(yrs>=2020)&(yrs<=2021)),('late',yrs>=2022),('other',(yrs<2020)|(yrs>2021))]+[(str(q),yrs==q) for q in years]:
  for m,v in pred.items():
   e=(yt-v)[mask]
   stats.append(dict(series=label,h=h,period=period,model=m,n=len(e),RMSE=score(e),MAE=np.abs(e).mean(),MSE=np.mean(e**2)))
  a,b,minimum,gap=profile(R[mask],z[mask])
  prof.append(dict(series=label,h=h,period=period,A=a,b=b,minimum=minimum,gap=gap,q1=np.sqrt(.01*minimum/a),q01=np.sqrt(.001*minimum/a)))
 if label=='SA':
  if perm:nullmap(F,x,y,T,h,pred)
  # Paired circular blocks, whole months; uncertainty is conditional on stored forecasts.
  for L in [6,12,24]:
   rng=np.random.default_rng(1700+L+h)
   idx=(rng.integers(0,240,size=(4000,240//L,1))+np.arange(L)[None,None,:])%240
   idx=idx.reshape(4000,-1)
   for m,n in [('G','D'),('G','C'),('G','P'),('BG','B'),('G','BG'),('D','C')]:
    e1=(yt-pred[m]).reshape(-1,N);e2=(yt-pred[n]).reshape(-1,N)
    for metric in ['RMSE','MAE']:
     def f(e,ii=None):
      means=np.mean(e**2 if metric=='RMSE' else abs(e),axis=1)
      av=means.mean() if ii is None else means[ii].mean(1)
      return np.sqrt(av) if metric=='RMSE' else av
     change=f(e1)-f(e2);delta=f(e1,idx)-f(e2,idx)
     lo,hi=np.quantile(delta,[.025,.975])
     boot.append(dict(h=h,L=L,contrast=m+'-'+n,metric=metric,delta=change,lo=lo,hi=hi))
  for i in range(N):
   g1=yt[i::N]-pred['G'][i::N];g2=yt[i::N]-pred['D'][i::N]
   cf.append(dict(h=h,state=order[i],drmse=score(g1)-score(g2),dmae=np.abs(g1).mean()-np.abs(g2).mean(),wintimes=(np.abs(g1)<np.abs(g2)).mean()))
  for yy in years:
   mask=yrs!=yy
   obs.append(dict(h=h,omit=yy,delta=score((yt-pred['G'])[mask])-score(R[mask]),mae=np.abs((yt-pred['G'])[mask]).mean()-np.abs(R[mask]).mean(),gap=profile(R[mask],z[mask])[-1]))
 print(label,h,[(m,round(score(yt-v),6)) for m,v in pred.items()],profile(R,z),flush=True)
if __name__=='__main__':
 start=time.time()
 with threadpool_limits(1):
  for h in [1,3]:
   evalrun('SA',h,True)
   evalrun('NSA',h,False)
  for nm,data in [('errors',stats),('fits',fitlog),('profile',prof),('placebos',maps),('blocks',boot),('states',cf),('delete_year',obs)]:save(data,nm)
  save(pd.DataFrame(swaps,columns=['year','recipient','positive','negative','contrast']),'swaps')
 print('seconds',time.time()-start,'python',sys.version,'numpy',np.__version__,'pandas',pd.__version__,'sklearn',sklearn.__version__)

