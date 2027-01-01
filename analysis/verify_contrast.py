"""Audit the fitted-rule and input crossover, and the paired month-block intervals.

Usage: python verify_contrast.py [analysis-directory]. This checks the stored
first-print and revised data. No external access or model-selection step occurs.
The boosted estimator uses the same scikit-learn implementation as the analysis.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import statistics
import sys
import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
out=root/'results'
graph=pd.read_csv(out/'graph.csv')
labels=graph.state.tolist()
n=len(labels)
assert n==48 and len(set(labels))==n
months=pd.date_range('2003-01-01','2024-12-01',freq='MS')
test=pd.date_range('2020-01-01','2024-12-01',freq='MS')
periods=['print','matched']
maps={'border':['border'],'commute':['commute'],'joint':['border','commute']}
bases=['D','B']

def data():
    d=pd.read_csv(root/'vintages/preliminary.csv',parse_dates=['date'])
    frozen=d.pivot(index='date',columns='state',values='value').loc[months,labels]
    final=pd.concat([pd.read_csv(root/'raw'/(lab+'UR.csv'),index_col=0,parse_dates=[0]).iloc[:,0] for lab in labels],axis=1).loc[months]
    assert frozen.shape==final.shape==(264,n)
    return {'print':frozen.to_numpy(),'matched':final.to_numpy()}

def weights():
    flows=pd.read_csv(root/'flows/flows.csv',index_col=0).loc[labels,labels].to_numpy()
    border=np.array([[a in row.split() for a in labels] for row in graph.neighbors],int)
    np.fill_diagonal(flows,0)
    assert flows.sum()==4666105 and border.sum()==214
    return np.array([border/border.sum(axis=1)[:,None],flows/flows.sum(axis=1)[:,None]])

def design(U,W,h):
    # Work in tenths of one percentage point, aggregate by sums minus own
    # values, and round the predictors to the target precision once.
    rates=np.rint(10*U).astype(int)
    np.testing.assert_allclose(rates/10,U,rtol=0,atol=1e-12)
    dx=np.diff(rates,axis=0)
    other=(dx.sum(axis=1)[:,None]-dx)/(n-1)
    regional=np.empty_like(other)
    for code in graph.division.unique():
        mask=(graph.division==code).to_numpy()
        sub=dx[:,mask]
        regional[:,mask]=(sub.sum(axis=1,keepdims=True)-sub)/(sub.shape[1]-1)
    dates=months[3+h:]
    target=(rates[3+h:]-rates[3:-h]).ravel()/10
    steps=len(dates)
    columns=[np.ones(len(target))]
    for values in [dx,other,regional]:
        for j in (2,1,0):
            columns.append(values[j:j+steps].ravel()/10)
    X=np.column_stack(columns).round(12)
    L=np.column_stack([(dx[2:2+steps]@w.T).ravel()/10 for w in W])
    assert L.shape==(n*steps,2)
    return X,L,target,dates.repeat(n)

def crossed_scores(datasets,h):
    result={}
    for training in periods:
        X,L,y,dates=datasets[training]
        for year in range(2020,2025):
            stop=pd.Timestamp(year=year,month=1,day=1)-pd.DateOffset(months=h)
            fitted=dates<=stop
            assert dates[fitted][-1]==stop
            check=dates.year==year
            coef,_,rank,_=lstsq(X[fitted],np.column_stack([y,L])[fitted],lapack_driver='gelsy')
            assert rank==10
            fit=HistGradientBoostingRegressor(learning_rate=.06,max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,
                                              l2_regularization=1,early_stopping=False,random_state=81)
            fit.fit(X[fitted],y[fitted])
            for inp in periods:
                features,links,_,tdates=datasets[inp]
                assert dates.equals(tdates)
                predicted=features[check]@coef
                preds=pd.DataFrame({'date':dates[check],'state':np.tile(labels,12),'D':predicted[:,0],
                                    'B':fit.predict(features[check]),'border':links[check,0]-predicted[:,1],
                                    'commute':links[check,1]-predicted[:,2]})
                result.setdefault((training,inp),[]).append(preds)
    return {k:pd.concat(parts,ignore_index=True) for k,parts in result.items()}

def select(x):
    v=x.reshape(-1,n).round(9)
    # Fraction of the last tied rank occupied by the first five slots.
    rank_low=pd.DataFrame(v).rank(axis=1,ascending=False,method='min').to_numpy()
    rank_high=pd.DataFrame(v).rank(axis=1,ascending=False,method='max').to_numpy()
    a=np.clip((6-rank_low)/(rank_high-rank_low+1),0,1)
    np.testing.assert_allclose(a.sum(axis=1),5)
    return a

def compare_all():
    frame=pd.read_csv(out/'new_panel.csv',parse_dates=['date'],float_precision='round_trip',low_memory=False)
    u=data()
    w=weights()
    listings={}
    out_rows=[]
    for h in (1,3):
        fits=crossed_scores({tag:design(values,w,h) for tag,values in u.items()},h)
        limit=test[0]-pd.DateOffset(months=h)
        for source in periods:
            rows=frame[(frame.h==h)&(frame['sample']==source)]
            baseline=rows[rows.date<=limit]
            check=rows[rows.date>=test[0]].set_index(['date','state']).loc[pd.MultiIndex.from_product([test,labels])]
            cols=['D','B','border','commute']
            np.testing.assert_allclose(fits[source,source][cols],check[cols],rtol=1.e-8,atol=2.e-9)
            for base in bases:
                for network,fields in maps.items():
                    Z=baseline[fields].to_numpy()
                    y=(baseline.target-baseline[base]).to_numpy()
                    b,_,rank,_=lstsq(Z,y,lapack_driver='gelsy')
                    assert rank==len(fields)
                    for inp in periods:
                        pred=fits[source,inp]
                        scores=pred[base].to_numpy()+pred[fields].to_numpy()@b
                        listings[base,network,source,inp]=select(scores)
        def measure(base,net,change,left,right):
            d=5-np.minimum(left,right).sum(axis=1)
            out_rows.extend((h,base,net,dt,change,slots) for dt,slots in zip(test,d))
        for base in bases:
            for network in maps:
                options={(tr,inp):listings[base,network,tr,inp] for tr in periods for inp in periods}
                pairs={'all':(('print','print'),('matched','matched')),
                       'inputs_print_fit':(('print','print'),('print','matched')),
                       'inputs_revised_fit':(('matched','matched'),('matched','print')),
                       'fit_print_inputs':(('print','print'),('matched','print')),
                       'fit_revised_inputs':(('matched','matched'),('print','matched'))}
                for change,(a,b) in pairs.items():
                    measure(base,network,change,options[a],options[b])
            for s in periods:
                measure(base,'paired_maps',s,listings[base,'border',s,s],listings[base,'commute',s,s])
        print(f'h={h}. Both training histories were refit for 2020 to 2024. Same-source forecasts and exposures agree.')
    idx=['h','base','network','date','change']
    observed=pd.read_csv(out/'crossed.csv',parse_dates=['date']).set_index(idx)['slots'].sort_index()
    rebuilt=pd.DataFrame(out_rows,columns=idx+['slots']).set_index(idx)['slots'].sort_index()
    assert rebuilt.index.equals(observed.index) and not rebuilt.index.has_duplicates
    np.testing.assert_allclose(rebuilt,observed,rtol=0,atol=2.e-10)
    print(f'{len(rebuilt):,} monthly list differences checked by common membership, including the crossed rule and input cases.')
    return rebuilt.reset_index()

def recompute_bounds(t):
    records=pd.read_csv(out/'contrast_blocks.csv')
    ids=['h','base','block']
    assert not records.duplicated(ids).any()
    assert set(records.block)=={6,12,24} and len(records)==12
    diffs=[]
    for a in records.itertuples(index=False):
        z=t[(t.h==a.h)&(t.base==a.base)]
        def choose(net,kind):
            v=z[(z.network==net)&(z.change==kind)].set_index('date').loc[test].slots.to_numpy()
            assert v.shape==(60,)
            return v
        signals=np.column_stack([choose('border','all'),choose('paired_maps','print'),choose('paired_maps','matched')])
        # Circular block sums by cumulative differences, with a partial block
        # at the end whenever the length does not divide the 60 target dates.
        cumulative=np.vstack([np.zeros((1,3)),np.cumsum(np.vstack([signals,signals]),axis=0)])
        rng=np.random.default_rng(8060+a.h+a.block)
        lengths=[min(a.block,60-j) for j in range(0,60,a.block)]
        starts=rng.integers(0,60,size=(4000,len(lengths)))
        sums=np.zeros((4000,3))
        for j,length in enumerate(lengths):
            first=starts[:,j]
            sums+=cumulative[first+length]-cumulative[first]
        draw=np.minimum(sums[:,0]-sums[:,1],sums[:,0]-sums[:,2])/60
        quant=statistics.quantiles(draw,n=40,method='inclusive')
        means=signals.mean(axis=0)
        high=max(means[1:])
        rebuilt=np.array([*means,means[0]-high,quant[0],quant[-1]])
        published=np.array([a.vintage,a.map_print,a.map_revised,a.difference,a.lo,a.hi])
        diffs.extend(abs(rebuilt-published))
        np.testing.assert_allclose(rebuilt,published,rtol=0,atol=2e-10)
        if a.block==12:
            print(f'h={a.h} {a.base}. 12-month contrast {rebuilt[3]:.6f} slots. Middle 95% [{rebuilt[4]:.6f}, {rebuilt[5]:.6f}].')
    print('All 12 contrasts and 4,000-draw intervals checked. Maximum error %.3g slots.'%max(diffs))
    print('PASS. Agreement is conditional on frozen data, the fitted specification and the common boosted-tree library.')
    print('The two crossed cases are retrospective diagnostics. Block intervals do not incorporate refitting or model selection.')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        recompute_bounds(compare_all())

