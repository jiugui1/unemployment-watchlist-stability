"""Isolate the cost of retaining stale lagged releases on a matched set of origin dates."""
from networks import *
snap=pd.read_csv('vintages/fredsd_lags.csv',parse_dates=['origin','date'])
rates=pd.read_csv('vintages/preliminary.csv',parse_dates=['date']).pivot(index='date',columns='state',values='value')[order]
ss={}
for date,a in snap.groupby('origin'):
    assert set(a.date)==set(pd.date_range(end=date,periods=4,freq='MS'))
    a=a.sort_values('date')
    assert a.snapshot.nunique()==1 and pd.Timestamp(a.snapshot.iloc[0]+'-01')>date
    np.testing.assert_allclose(a[order].iloc[-1],rates.loc[date],atol=1.e-10)
    ss[date]=a.set_index('date')[order]
d=pd.read_csv(out/'new_decisions.csv')
rh=pd.read_csv(out/'new_threshold.csv')
rows=[]
for h in [1,3]:
    f,y,z,dates=build(rates,h,True)
    orig=pd.date_range('2020-01','2024-12',freq='MS')-pd.DateOffset(months=h)
    for yr in range(2020,2025):
        j=np.where(dates.year==yr)[0][0]
        k=(j-h+1)*48
        selected=[t for t in orig if (t+pd.DateOffset(months=h)).year==yr and t in ss]
        X=[];Z=[]
        for t in selected:
            a=ss[t].values
            lag=(np.diff(np.rint(a*10),axis=0)[::-1].T/10)
            X.append(np.round(np.column_stack([np.ones(N),lag,C@lag,D@lag]),12))
            Z.append(W@lag[:,0])
        x=np.vstack(X);w=np.concatenate(Z)
        res=w-x@proj(f[:k],z[:k,0])
        for b,fit in [('D',x@proj(f[:k],y[:k])),('B',fit_boost(f[:k],y[:k],x))]:
            slope=rh[(rh['sample']=='print')&(rh.h==h)&(rh.base==b)&(rh.network=='border')].coefficient.iloc[0]
            ctr=shares((fit+slope*res).reshape(-1,48))
            for i,t in enumerate(selected):
                date=(t+pd.DateOffset(months=h)).strftime('%Y-%m-%d')
                z0=d[(d.date==date)&(d.h==h)&(d.base==b)&(d.network=='border')]
                pp=z0[z0['sample']=='print'].set_index('state').loc[order].central.values
                rr=z0[z0['sample']=='matched'].set_index('state').loc[order].central.values
                rows.append([h,b,date,t.strftime('%Y-%m-%d'),abs(pp-rr).sum()/2,abs(ctr[i]-pp).sum()/2,abs(ctr[i]-rr).sum()/2])
log=pd.DataFrame(rows,columns=['h','base','target','origin','print_vs_revised','snapshot_vs_print','snapshot_vs_revised'])
log.to_csv(out/'snapshot.csv',index=False)
print(log.groupby(['h','base']).agg({'origin':'count','print_vs_revised':'mean','snapshot_vs_print':'mean','snapshot_vs_revised':'mean'}).to_string())

