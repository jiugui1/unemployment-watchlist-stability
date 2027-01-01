"""Post hoc contrasts after the large print/revised discrepancy.
Cross an entire fitted rule (including projection and calibrated slopes) with a monthly input vector.
No crossed case is a claim about a feasible real-time forecast.
"""
from networks import *
a=pd.read_csv('vintages/preliminary.csv',parse_dates=['date','release_date'])
actual=a.pivot(index='date',columns='state',values='value')[order]
rev=panel('UR').loc[actual.index]
records=pd.read_csv(out/'new_threshold.csv')
forecast=pd.read_csv(out/'new_decisions.csv')
sources=['print','matched']
def dist(r,s):return abs(r-s).sum(1)/2
def central(data,base,source,net,h):
    q=records[(records['sample']==source)&(records.h==h)&(records.base==base)&(records.network==net)].iloc[0]
    z=data[base].to_numpy()
    z=z+q.coefficient*data['border' if net!='commute' else 'commute'].to_numpy()
    if net=='joint':z+=q.coef2*data.commute.to_numpy()
    return shares(z.reshape(-1,N))
results=[];logs=[]
for h in [1,3]:
    f={s:build(u,h,True) for s,u in zip(sources,[actual,rev])}
    pred={}
    for train in sources:
        F,y,Z,dates=f[train]
        batch={s:[] for s in sources}
        for yr in range(2020,2025):
            j=np.where(dates.year==yr)[0][0]
            k=(j-h+1)*N
            v=slice(j*N,(j+12)*N)
            X=F[:k]
            pi=proj(X,Z[:k]);b=proj(X,y[:k])
            trees=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,learning_rate=.06,min_samples_leaf=50,l2_regularization=1,early_stopping=False,random_state=81).fit(X,y[:k])
            for inp in sources:
                xf,_,zf,_=f[inp]
                d=pd.DataFrame(zf[v]-xf[v]@pi,columns=names)
                d['D']=xf[v]@b;d['B']=trees.predict(xf[v])
                batch[inp].append(d)
        for inp in sources:pred[train,inp]=pd.concat(batch[inp],ignore_index=True)
    dates=dates[dates.year>=2020].strftime('%Y-%m-%d')
    for base in ['D','B']:
        L={}
        for net in ['border','commute','joint']:
            for train in sources:
                for inp in sources:
                    w=central(pred[train,inp],base,train,net,h)
                    L[train,inp,net]=w
                    if train==inp:
                        ref=forecast[(forecast['sample']==train)&(forecast.base==base)&(forecast.network==net)&(forecast.h==h)]
                        np.testing.assert_allclose(ref.central.to_numpy(),w.ravel(),atol=1.e-9)
            pp=L['print','print',net];rr=L['matched','matched',net]
            pr=L['print','matched',net];rp=L['matched','print',net]
            for diff,ref,c in [('all',pp,rr),('inputs_print_fit',pp,pr),('fit_print_inputs',pp,rp),('inputs_revised_fit',rr,rp),('fit_revised_inputs',rr,pr)]:
                for d,n in zip(dates,dist(ref,c)):results.append([h,base,net,d,diff,n])
        for sample in sources:
            ds=dist(L[sample,sample,'border'],L[sample,sample,'commute'])
            for d,n in zip(dates,ds):results.append([h,base,'paired_maps',d,sample,n])
res=pd.DataFrame(results,columns=['h','base','network','date','change','slots'])
res.to_csv(out/'crossed.csv',index=False)
print(res.groupby(['h','base','network','change']).slots.mean().unstack().round(4))
# Descriptive paired block intervals. Subtract the larger of the two average within-vintage
# map changes, repeating the max operation in every 12-month resample.
rows=[]
for (h,b),a in res.groupby(['h','base']):
    z=a[a.change.isin(['all','print','matched'])].pivot(index='date',columns=['network','change'],values='slots')
    val=np.column_stack([z.loc[:,('border','all')],z.loc[:,('paired_maps','print')],z.loc[:,('paired_maps','matched')]])
    assert val.shape==(60,3)
    for size in [6,12,24]:
        rnd=np.random.default_rng(8060+size+h)
        indices=(rnd.integers(0,60,size=(4000,(60+size-1)//size,1))+np.arange(size))%60
        mm=val[indices.reshape(4000,-1)[:,:60]].mean(axis=1)
        g=mm[:,0]-mm[:,1:].max(axis=1)
        x=val.mean(axis=0)
        rows.append([h,b,size,*x,x[0]-max(x[1:]),*np.quantile(g,[.025,.975])])
rr=pd.DataFrame(rows,columns=['h','base','block','vintage','map_print','map_revised','difference','lo','hi'])
rr.to_csv(out/'contrast_blocks.csv',index=False)
print(rr.round(4).to_string(index=False))

