"""Numerical sensitivity. Keep the archived one-map signal, use integer-tenth increments for tree inputs, and round computed means to 12 decimals."""
from pathlib import Path
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import pandas as pd,numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import sys
from threadpoolctl import threadpool_limits
base=Path(__file__).resolve().parent
states=pd.read_csv(base/'results/graph.csv')
cols=states.state.values
N=len(cols)
div=states.division.to_numpy()
x=pd.concat([pd.read_csv(base/'raw'/(k+'UR.csv'),parse_dates=[0],index_col=0) for k in cols],axis=1).loc['1976-01-01':'2024-12-01']
u=np.rint(x.values*10).astype(int)
assert np.max(abs(u/10-x.values))<1e-10
dx=np.diff(u,axis=0,prepend=0)
A=np.array([[s in k.split() for s in cols] for k in states.neighbors])
W=A/A.sum(axis=1,keepdims=True)
D=(div[:,None]==div[None,:]).astype(int)-np.eye(N,dtype=int)
C=np.ones((N,N),dtype=int)-np.eye(N,dtype=int)
def alloc(v):
    v=v.round(9)
    m=np.sort(v,axis=1)[:,[-5]]
    U=v>m
    E=v==m
    return U+E*(5-U.sum(1,keepdims=True))/E.sum(1,keepdims=True)
for h in (1,3):
    d=pd.read_csv(base/f'results/SA{h}.csv')
    ix=np.arange(3,len(u)-h)
    lag=dx[ix[:,None]-np.arange(3)].transpose(0,2,1)
    y=((u[ix+h]-u[ix])/10).reshape(-1)
    features=np.concatenate([np.ones((len(ix),N,1)),lag/10, (C@lag)/470, (D@lag)/(D.sum(axis=1)[None,:,None]*10), (W@lag[:,:,[0]])/10],axis=2)
    F=features.reshape(-1,11).round(12)
    t=x.index[ix+h]
    pred=[]
    for year in range(2005,2025):
        i=np.where(t.year==year)[0][0]
        idx=slice(i*N,(i+12)*N)
        k=(i-h+1)*N
        preds=[]
        for p in (10,11):
            q=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,learning_rate=.06,min_samples_leaf=50,l2_regularization=1,early_stopping=False,random_state=81)
            with threadpool_limits(1):
                q.fit(F[:k,:p],y[:k]);preds.append(q.predict(F[idx,:p]))
        pred.extend(np.stack(preds,axis=1))
    pred=np.array(pred)
    obs=d.target.values
    assert np.allclose(y[-len(obs):],obs)
    for label,mat in [('original',d[['B','BG']].values),('decimal',pred)]:
        E=mat-obs[:,None];delta=np.sqrt(np.mean(E**2,axis=0))
        mae=np.mean(abs(E),axis=0)
        print('h',h,label,'rmse',delta,'delta',delta[1]-delta[0],'mae',mae,'delta',mae[1]-mae[0],flush=True)
        k=(181-h)*N
        z=d.z.values
        zh=z[:k];res=obs[:k]-mat[:k,0]
        b=(res@zh)/(zh@zh)
        q=np.sqrt(.001*np.sum((res-b*zh)**2)/(zh@zh))
        m=60*N
        L=alloc((mat[-m:,0]+(b-q)*z[-m:]).reshape(60,N));H=alloc((mat[-m:,0]+(b+q)*z[-m:]).reshape(60,N))
        a=np.sum(abs(L-H),axis=1)/2
        gaps=np.abs(((L-H)*obs[-m:].reshape(60,N)).sum(axis=1)/5)
        print('b',b,'q',q,'changed',np.sum(a>1e-8),a.mean(),'mean abs gap',gaps.mean(),'large',np.sum(gaps>=.1-1e-8),flush=True)
