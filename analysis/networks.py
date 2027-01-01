"""Cross-network, matched-vintage and joint sensitivity analysis. See extension_plan.md."""
from run import *
from pathlib import Path
import argparse
def network(name,reverse=False):
    a=pd.read_csv('flows/'+name+'.csv',index_col=0).loc[order,order].to_numpy(dtype=float)
    np.fill_diagonal(a,0.)
    if reverse:a=a.T
    return a/a.sum(1,keepdims=True)
U=network('flows')
grids={'border':W,'commute':U,'early':network('flows0610'),'reverse':network('flows',True)}
names=list(grids)
def fit_boost(X,y,x):
    return HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,learning_rate=.06,min_samples_leaf=50,l2_regularization=1,early_stopping=False,random_state=81).fit(X,y).predict(x)
def build(u,h,decimal):
    v=u.to_numpy()
    if decimal:v=np.rint(v*10)
    dc=np.diff(v,axis=0,prepend=np.nan)
    t=np.arange(3,len(v)-h)
    lag=np.stack([dc[t-i] for i in range(3)],axis=2)
    y=v[t+h]-v[t]
    if decimal:lag/=10;y/=10
    X=np.concatenate([np.ones((len(t),N,1)),lag,C@lag,D@lag],axis=2)
    if decimal:X=np.round(X,12)
    Z=np.stack([lag[:,:,0]@T.T for T in grids.values()],axis=2)
    return X.reshape(-1,10),y.ravel(),Z.reshape(-1,len(grids)),u.index[t+h]
def fixed(sample,h,u,decimal,first_year=2005):
    X,y,Z,dates=build(u,h,decimal)
    rows=[]
    for yr in range(first_year,2025):
        j=np.where(dates.year==yr)[0][0]
        end=(j-h+1)*N;v=slice(j*N,(j+12)*N)
        assert dates[j-h]==dates[j]-pd.DateOffset(months=h)
        f=X[:end]
        r=Z[v]-X[v]@proj(f,Z[:end])
        d=pd.DataFrame(r,columns=names)
        d['D']=X[v]@proj(f,y[:end])
        d['B']=fit_boost(f,y[:end],X[v])
        d['target']=y[v]
        d['date']=dates[j:j+12].repeat(N);d['state']=order*12
        d['sample']=sample;d['h']=h
        d['last_train']=dates[j-h]
        rows.append(d)
    return pd.concat(rows,ignore_index=True)
def shares(x,k=5):
    x=np.round(x,9)
    cut=np.sort(x,axis=1)[:,[-k]]
    hi=x>cut;eq=x==cut
    return hi+eq*((k-hi.sum(1,keepdims=True))/eq.sum(1,keepdims=True))
def calibrate(a,b,net):
    z=a[['border','commute'] if net=='joint' else [net]].values
    x=a[b].values
    y=a.target.values
    h=a.h.iloc[0]
    cut=a.date<=pd.Timestamp('2020-01-01')-pd.DateOffset(months=int(h))
    cond=a.date>='2020-01-01'
    u=z[cut];r=(y-x)[cut];A=u.T@u/len(r)
    bhat=np.linalg.solve(A,r@u/len(r))
    loss=np.mean((r-u@bhat)**2)
    eigen=np.linalg.eigvalsh(A);assert eigen[0]>1e-12 and loss>0.
    weeks=a[cond].date.drop_duplicates().dt.strftime('%Y-%m-%d').values
    z=z[cond].reshape(-1,N,len(bhat));x=x[cond].reshape(-1,N);y=y[cond].reshape(-1,N)
    mid=x+z@bhat
    Inv=np.linalg.inv(A)
    radius=np.sqrt(.001*loss/A[0,0])
    center=shares(mid);a6=shares(mid,6)-center
    lo=shares(x+(z@(bhat-radius))) if net!='joint' else None
    hi=shares(x+(z@(bhat+radius))) if net!='joint' else None
    rows=[];records=[]
    for t,date in enumerate(weeks):
        v=mid[t];u=z[t]
        # Use continuous scores for crossing radii, retain ties with identical signals as a block.
        kth=np.sort(v)[-5]
        share=(v>kth)+(v==kth)*((5-(v>kth).sum())/(v==kth).sum())
        i,j=np.where((share[:,None]>0)&(share[None,:]<1))
        dif=u[i]-u[j]
        norm2=np.einsum('ij,jk,ik->i',dif,Inv,dif)
        positive=np.max(abs(dif),axis=1)>1.e-12
        i,j,dif,norm2=i[positive],j[positive],dif[positive],norm2[positive]
        gaps=v[i]-v[j]
        eps=gaps*gaps/(norm2*loss)
        arg=eps.argmin()
        p=eps[arg]
        wit=bhat-gaps[arg]*(Inv@dif[arg])/norm2[arg]
        assert abs((wit-bhat)@A@(wit-bhat)/loss-p)<1.e-8
        proj_at_tie=x[t]+u@wit
        assert abs(proj_at_tie[i[arg]]-proj_at_tie[j[arg]])<2.e-9
        ids=np.unique(j[np.isclose(eps,p,rtol=1e-9,atol=1e-16)])
        sixth=a6[t]
        extra=np.zeros(N);extra[ids]=1/len(ids)
        assigned=center[t]
        # Evaluate additional state only for initially strict membership with tolerance crossing.
        flag=(p<=.001)
        strict=not np.any((assigned>1.e-9)&(assigned<1-1.e-9))
        if net!='joint':
            slots=abs(hi[t]-lo[t]).sum()/2
            absgap=abs((hi[t]-lo[t])@y[t]/5)
            assert flag==(slots>1.e-8),(date,p,slots)
        else:slots=absgap=np.nan
        rows.append(dict(sample=a['sample'].iloc[0],h=h,base=b,network=net,date=date,calibration_n=len(r),eps_limit=.001,epsilon_percent=100*p,flag=int(flag),inside=order[i[arg]],outside=order[j[arg]],challengers=' '.join(order[k] for k in ids),initial_strict=int(strict),coefficient=bhat[0],coef2=bhat[1] if len(bhat)>1 else np.nan,witness=wit[0],witness2=wit[1] if len(wit)>1 else np.nan,condition=eigen[-1]/eigen[0],minimum=loss,slots=slots,actual_gap=absgap,challenger_change=extra@y[t],sixth_change=sixth@y[t],additional_gain=(extra-sixth)@y[t],distinct=int(abs(extra-sixth).sum()>1.e-8),mse_center=np.mean((mid[t]-y[t])**2),mse_base=np.mean((x[t]-y[t])**2),mae_center=np.mean(abs(mid[t]-y[t])),mae_base=np.mean(abs(x[t]-y[t]))))
        records.append(pd.DataFrame({'sample':a['sample'].iloc[0],'h':h,'base':b,'network':net,'date':date,'state':order,'central':assigned,'score':v,'weights_extra':extra,'weights_sixth':sixth}))
    return pd.DataFrame(rows),pd.concat(records,ignore_index=True)
def all_thresholds(df):
    allr=[];allv=[]
    for (s,h),a in df.groupby(['sample','h']):
        assert all(a.state==np.tile(order,len(a)//48))
        for base in ['D','B']:
            for net in (names+['joint'] if s=='main' else ['border','commute','joint']):
                r,v=calibrate(a,base,net);allr.append(r);allv.append(v)
    r=pd.concat(allr,ignore_index=True);v=pd.concat(allv,ignore_index=True)
    r.to_csv(out/'new_threshold.csv',index=False);v.to_csv(out/'new_decisions.csv',index=False)
    sums=[]
    for key,a in r.groupby(['sample','h','base','network']):
        b=a[(a.flag==1)&(a.initial_strict==1)]
        sums.append([*key,len(a),a.flag.sum(),a.epsilon_percent.median(),np.mean(a.slots),np.mean(a.actual_gap),np.sqrt(a.mse_center.mean()),np.sqrt(a.mse_base.mean()),a.mae_center.mean(),a.mae_base.mean(),(a.actual_gap>=.1-1.e-9).sum() if a.actual_gap.notna().all() else np.nan,len(b),b.distinct.sum(),b.additional_gain.mean(),(b.additional_gain>1.e-8).sum(),(b.additional_gain< -1.e-8).sum(),a.condition.iloc[0]])
    ss=pd.DataFrame(sums,columns=['sample','h','base','network','n','flags','median_pct','slots','actual_gap','rmse','baseline','mae','base_mae','gaps_ge_01','strict_flags','distinct','gain','better','worse','condition'])
    ss.to_csv(out/'new_summary.csv',index=False)
    print(ss.round(6).to_string(index=False))
if __name__=='__main__':
    panels=[]
    for h in [1,3]:
        d=fixed('main',h,panel('UR'),False)
        initial=pd.read_csv(out/f'SA{h}.csv')
        assert np.allclose(d[['D','B','target','border']],initial[['D','B','target','z']],atol=1.e-10)
        panels.append(d)
        panels.append(fixed('rounded',h,panel('UR'),True))
    df=pd.concat(panels,ignore_index=True)
    df.to_csv(out/'base_panel.csv',index=False)
    df.to_csv(out/'new_panel.csv',index=False)
    all_thresholds(df)

