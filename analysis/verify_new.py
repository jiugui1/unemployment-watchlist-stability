"""Independent checks of the state-network analysis.

Run python verify_new.py [analysis-directory] once new_panel.csv and
new_threshold.csv are present inside results/. Nothing is downloaded.
This program does not import any of the analysis-generating scripts.
"""
import os
for setting in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[setting]='1'
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import scipy.linalg as la
from threadpoolctl import threadpool_limits

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
res=root/'results'
order='AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
fips='01 04 05 06 08 09 10 12 13 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56'.split()
dic=dict(zip(fips,order))
n=len(order)

def normalise(flow):
    arr=flow.astype(float).copy()
    np.fill_diagonal(arr,0)
    assert (arr>=0).all() and np.min(arr.sum(axis=1))>0
    arr=arr/arr.sum(axis=1,keepdims=True)
    assert np.all(arr.diagonal()==0)
    np.testing.assert_allclose(arr.sum(axis=1),1,atol=1e-14,rtol=0)
    return arr

def networks():
    links={}
    for label,year,file,inter in [('commute','2015','flows.csv',4666105),('early','2010','flows0610.csv',4524587)]:
        path=root/'flows'/('net'+year+'.zip')
        if path.exists():
            # Independently aggregate the source=home, target=work county edges.
            # The meaning of the source and target is from the archive description.
            with ZipFile(root/'flows'/('net'+year+'.zip')) as z:
                nodes=pd.read_csv(z.open('nodes.csv'),skiprows=1,names=['id','county','state','code'],dtype={'code':str})
                edges=pd.read_csv(z.open('edges.csv'),skiprows=1,names=['home','work','workers','moe'])
            assert nodes.id.is_unique and nodes.code.is_unique and not edges.duplicated(['home','work']).any()
            mapping=nodes.set_index('id').code.str[:2].map(dic)
            assert set(mapping.dropna())==set(order)
            t=edges.groupby([edges.home.map(mapping),edges.work.map(mapping)]).workers.sum().unstack(fill_value=0)
            raw=t.loc[order,order].to_numpy()
            stored=pd.read_csv(root/'flows'/file,index_col='residence')
            np.testing.assert_array_equal(raw,stored.loc[order,order].to_numpy())
            print('County-level reconciliation passed for',year)
        else:
            stored=pd.read_csv(root/'flows'/file,index_col='residence')
            assert stored.shape==(n,n)
            raw=stored.loc[order,order].to_numpy()
            assert np.isfinite(raw).all() and (raw>=0).all()
            print('Using state matrix for',year,'without the optional county-level reconciliation.')
        assert raw.sum()-np.trace(raw)==inter and not np.allclose(raw,raw.T)
        links[label]=normalise(raw)
        if label=='commute':
            links['reverse']=normalise(raw.T)
        print(f'ACS period ending {year}. Checked the state flow matrix. Interstate total {inter:,}.')
    graph=pd.read_csv(res/'graph.csv').set_index('state').loc[order]
    matrix=np.array([[a in row.split() for a in order] for row in graph.neighbors])
    assert np.array_equal(matrix,matrix.T) and matrix.sum()==214
    links['border']=normalise(matrix)
    return links, graph.division.to_numpy()

def original_inputs():
    dates=pd.date_range('1976-01-01','2024-12-01',freq='MS')
    t=pd.concat([pd.read_csv(root/'raw'/(s+'UR.csv'),index_col=0,parse_dates=[0]).iloc[:,0] for s in order],axis=1).loc[dates]
    assert t.shape==(588,n) and not t.isna().any().any()
    t.columns=order
    return t

def check_release_calendar(p):
    d=pd.read_csv(root/'vintages/preliminary.csv',parse_dates=['date','release_date'])
    manifest=pd.read_csv(root/'vintages/sources.csv',parse_dates=['date','release_date'])
    assert not d.duplicated(['date','state']).any()
    assert (d.groupby('date').size()==n).all() and (d.groupby('date').release_date.nunique()==1).all()
    assert set(d.state)==set(order) and set(d.filename)<=set(manifest.filename)
    lookup=manifest.groupby('filename').release_date.first()
    assert (d.filename.map(lookup)==d.release_date).all()
    first=d.groupby('date').release_date.first()
    assert first.is_monotonic_increasing and ((first.index+pd.DateOffset(months=1))<=first).all()
    dates=pd.date_range('2003-01-01','2024-12-01',freq='MS')
    assert first.index.equals(dates)
    assert first[first.duplicated(keep=False)].index.strftime('%Y-%m').tolist()==['2013-09','2013-10']
    assert first.loc['2013-09-01']==pd.Timestamp('2013-11-22')
    for (sample,h),frame in p[p['sample'].isin(['matched','print'])].groupby(['sample','h']):
        orig=frame.date-pd.DateOffset(months=h)
        training=pd.to_datetime(frame.last_train)
        assert (training.map(first)<=orig.map(first)).all()
        assert (orig.map(first)<frame.date.map(first)).all()
        assert (frame.date.map(first)==pd.to_datetime(frame.date_issued)).all()
        assert (orig.map(first)==pd.to_datetime(frame.origin_issued)).all()
        cutoff=pd.Timestamp('2020-01-01')-pd.DateOffset(months=h)
        cal=frame.loc[frame.date<=cutoff]
        assert cal.date.map(first).max()<=first[cutoff]
        test=frame.date>='2020-01-01'
        assert orig[test].map(first).min()==first[cutoff]
        print(f'{sample} h={h}. Verified ordering of {len(frame):,} state targets. Last calibration release {first[cutoff].date()}.')
    print('Checked archived release labels and file correspondence. No independent text extraction from release pages.')
    return d.pivot(index='date',columns='state',values='value').loc[dates,order]

def verify_panel(p,links,div):
    # Work in integer tenths for changes, and use sums minus own values
    # to reconstruct equal-weight means without multiplying by weight matrices.
    main=original_inputs()
    inputs={'main':main,'rounded':main}
    if set(p['sample'])&{'print','matched'}:
        prints=check_release_calendar(p)
        inputs.update({'print':prints,'matched':main.loc[prints.index]})
    for label,rates in inputs.items():
        if (p['sample']==label).any():
            check_one_panel(p[p['sample']==label],links,div,label,rates)

def check_one_panel(p,links,div,label,rates):
    t=rates.index
    u=np.rint(10*rates.to_numpy()).astype(int)
    np.testing.assert_allclose(u/10,rates.to_numpy(),atol=1e-12,rtol=0)
    delta=np.diff(u,axis=0,prepend=0)
    broad=(delta.sum(axis=1,keepdims=True)-delta)/(n-1)
    group=np.zeros_like(broad,dtype=float)
    for g in np.unique(div):
        mask=div==g
        r=delta[:,mask]
        group[:,mask]=(r.sum(axis=1,keepdims=True)-r)/(r.shape[1]-1)
    for h,frame in p.groupby('h'):
        dates=pd.DatetimeIndex(sorted(frame.date.unique()))
        wanted=pd.date_range('2008-01-01' if label in ('print','matched') else '2005-01-01','2024-12-01',freq='MS')
        if label in ('print','matched') and h==1:
            wanted=wanted[wanted!=pd.Timestamp('2013-10-01')]
        assert dates.equals(wanted)
        cols=[m for m in links if m in frame.columns and frame[m].notna().any()]
        assert 'border' in cols and 'commute' in cols
        dates_full=t[3+h:]
        orig=np.arange(3,len(t)-h)
        X=np.column_stack([np.ones(len(orig)*n)]+[(a[orig-j]/10).ravel() for a in (delta,broad,group) for j in range(3)])
        exposures=np.column_stack([((delta[orig]/10)@links[name].T).ravel() for name in cols])
        Y=((u[orig+h]-u[orig])/10).ravel()
        predictions=[]
        for year in dates.year.unique():
            first=pd.Timestamp(year=year,month=1,day=1)-pd.DateOffset(months=h)
            train=np.repeat(dates_full<=first,n)
            test=np.repeat((dates_full.year==year)&dates_full.isin(dates),n)
            assert (pd.to_datetime(frame.loc[frame.date.dt.year==year,'last_train'])==first).all()
            assert dates_full[train[::n]][-1]==first
            # Direct joint right-hand sides. Fit the baseline and all raw
            # exposures using pivoted QR on dates up to the first origin.
            M=np.column_stack([Y,exposures])
            pars,_,rank,_=la.lstsq(X[train],M[train],lapack_driver='gelsy')
            assert rank==X.shape[1]
            yhat=X[test]@pars
            predictions.append(np.column_stack([Y[test],yhat[:,0],exposures[test]-yhat[:,1:]]))
        values=frame.set_index(['date','state']).loc[pd.MultiIndex.from_product([dates,order]),['target','D']+cols].to_numpy()
        expected=np.vstack(predictions)
        err=np.max(np.abs(values-expected))
        np.testing.assert_allclose(values,expected,rtol=1e-9,atol=2e-9)
        print(f'{label} h={h}. Matched {len(values):,} targets, the linear baseline and residual signals {cols}. Maximum absolute error {err:.3g}.')

def constrained_solutions(Z,f,b,R,SSE,k=5):
    """Directly optimise along every cross-cutoff equality constraint.

    For two unknowns a particular coefficient solves the equality. A vector
    perpendicular to the equality normal spans the remaining line. An ordinary
    scalar regression along this line minimises the constrained loss. For one
    unknown every feasible equality has just one coefficient. The upper triangle
    from the calibration QR factorisation gives the squared norm of the change
    in fitted values without forming or inverting a Gram matrix.
    """
    central=f+Z@b
    cutoff=np.sort(central)[-k]
    hi=central>cutoff
    ties=central==cutoff
    share=hi+(k-hi.sum())*ties/ties.sum()
    I,J=np.where((share[:,None]>0)&(share[None,:]<1))
    A=Z[I]-Z[J]
    useful=np.max(np.abs(A),axis=1)>1e-12
    I,J,A=I[useful],J[useful],A[useful]
    if not len(I):return np.empty(0),I,J,np.empty((0,len(b)))
    rhs=f[J]-f[I]
    if Z.shape[1]==1:
        constrained=(rhs/A[:,0])[:,None]
    else:
        assert Z.shape[1]==2
        column=(np.abs(A[:,1])>np.abs(A[:,0])).astype(int)
        row=np.arange(len(column))
        particular=np.zeros_like(A)
        particular[row,column]=rhs/A[row,column]
        tangent=np.column_stack([A[:,1],-A[:,0]])
        tangent/=np.max(np.abs(tangent),axis=1)[:,None]
        design=tangent@R.T
        response=(b-particular)@R.T
        coord=np.sum(response*design,axis=1)/np.sum(design**2,axis=1)
        constrained=particular+tangent*coord[:,None]
    costs=100*np.sum(((constrained-b)@R.T)**2,axis=1)/SSE
    return costs,I,J,constrained

def slots(score,k):
    # Sort by rank and share the k-th unit among exact ties after rounding.
    x=np.round(score,9)
    threshold=np.sort(x)[-k]
    result=np.zeros(len(x))
    result[x>threshold]=1.
    result[x==threshold]=(k-result.sum())/np.sum(x==threshold)
    return result

def close(x,y):
    np.testing.assert_allclose(x,y,rtol=2.e-7,atol=2.e-9)

def verify_decisions(row,month,b,Z,SSE,z,f,values,I,J,slopes,jbest):
    labels=month.state.to_numpy()
    y=month.target.to_numpy()
    target=values.min()
    assert int(target<=100*row.eps_limit)==row.flag
    close(row.minimum,SSE/len(Z))
    assert len(Z)==row.calibration_n
    close(np.array([row.coefficient,row.coef2])[:len(b)],b)
    close(np.array([row.witness,row.witness2])[:len(b)],slopes[jbest])
    central=f+z@b
    close([(central-y)@(central-y)/len(y),np.abs(central-y).mean(),(f-y)@(f-y)/len(y),np.abs(f-y).mean()],
          [row.mse_center,row.mae_center,row.mse_base,row.mae_base])
    core=slots(central,5)
    sixth=slots(central,6)-core
    assert np.isclose(sixth.sum(),1) and np.all(sixth>=0)
    strict=np.count_nonzero(core)==5
    assert int(strict)==row.initial_strict
    if strict:
        all_j=np.unique(J[np.isclose(values,target,rtol=1.e-9,atol=1.e-14)])
        assert set(labels[all_j])==set(row.challengers.split()),(row,labels[all_j])
        alt=np.zeros(len(f))
        alt[all_j]=1/len(all_j)
        assert np.all(core[all_j]==0)
        assert int(np.max(abs(sixth-alt))>1.e-9)==row.distinct
        close([alt@y,sixth@y,(alt-sixth)@y],
              [row.challenger_change,row.sixth_change,row.additional_gain])
    if len(b)==1:
        distance=np.sqrt(SSE*row.eps_limit/np.sum(Z*Z))
        low=slots(f+z[:,0]*(b[0]-distance),5)
        high=slots(f+z[:,0]*(b[0]+distance),5)
        close([np.sum(abs(low-high))/2,abs((low-high)@y/5)],
              [row.slots,row.actual_gap])
    else:
        assert np.isnan(row.slots) and np.isnan(row.actual_gap)

def verify_thresholds(p,t):
    ids=['sample','h','base','network','date']
    if 'k' in t.columns:t=t[t.k==5]
    assert not p.duplicated(['sample','h','date','state']).any()
    assert not t.duplicated(ids).any()
    assert 'main' in set(t['sample']) and {'border','commute','joint'}.issubset(set(t.network))
    count=0
    sets={}
    for (sample,h,base,network),rows in t.groupby(ids[:-1]):
        panel=p[(p['sample']==sample)&(p.h==h)]
        cols=['border','commute'] if network=='joint' else [network]
        start=pd.Timestamp('2020-01-01')
        cutoff=start-pd.DateOffset(months=h)
        if 'calibration_end' in rows.columns: cutoff=pd.Timestamp(rows.calibration_end.iloc[0])
        fit=panel[panel.date<=cutoff]
        test=panel[(panel.date>=start)&(panel.date<'2025-01-01')]
        assert len(fit)>0 and len(test)>0 and set(test.date)==set(rows.date)
        assert fit.date.max()<=cutoff and (test.groupby('date').size()==n).all()
        if sample=='main':
            assert len(fit)==(181-h)*n and len(rows)==60
        Z=fit[cols].to_numpy()
        v=(fit.target-fit[base]).to_numpy()
        Q,R=la.qr(Z,mode='economic')
        assert np.linalg.matrix_rank(R)==len(cols)
        b=la.solve_triangular(R,Q.T@v)
        SSE=np.sum((v-Z@b)**2)
        assert SSE>0
        max_diff=0.
        points=0
        monthly={dt:a for dt,a in test.groupby('date')}
        for row in rows.itertuples(index=False):
            month=monthly[row.date]
            z=month[cols].to_numpy()
            f=month[base].to_numpy()
            sets[sample,h,base,network,row.date]=pd.Series(slots(f+z@b,5),index=month.state).loc[order].to_numpy()
            values,I,J,slopes=constrained_solutions(z,f,b,R,SSE)
            if not len(values):
                assert np.isinf(row.epsilon_percent)
                points+=1
                continue
            mincost=values.min()
            error=abs(row.epsilon_percent-mincost)
            assert np.isclose(mincost,row.epsilon_percent,atol=2.e-9,rtol=2.e-6),(sample,h,base,network,row.date,row.epsilon_percent,mincost)
            max_diff=max(max_diff,error)
            jbest=int(np.argmin(values))
            if hasattr(row,'inside') and hasattr(row,'outside'):
                labels=month.state.to_numpy()
                which=np.flatnonzero((labels[I]==row.inside)&(labels[J]==row.outside))
                assert len(which)==1,(sample,h,base,network,row.date,row.inside,row.outside)
                jbest=which[0]
                assert np.isclose(values[jbest],mincost,rtol=2.e-6,atol=2.e-9)
            tied=f+z@slopes[jbest]
            level=tied[I[jbest]]
            assert abs(level-tied[J[jbest]])<1e-8
            assert np.count_nonzero(tied>level+1e-8)<5 and np.count_nonzero(tied>=level-1e-8)>5
            direct=100*(np.sum((v-Z@slopes[jbest])**2)/SSE-1)
            assert np.isclose(direct,mincost,atol=2.e-9,rtol=2.e-6)
            verify_decisions(row,month,b,Z,SSE,z,f,values,I,J,slopes,jbest)
            points+=1
        print(f'{sample:12s} h={h} {base} {network:12s} {points:3d} checks. Max error {max_diff:.3g} in percent units.')
        count+=points
    assert count==len(t)
    if {'print','matched'}<=set(p['sample']):
        check_distances(p,sets)
    print(f'PASS. Verified {count:,} conditional threshold calculations at five places.')
    print('Checked loss minima, crossing witnesses, the 0.1% flags, forecast errors, one-network endpoint outcomes,')
    print('and challengers against the next available place when the central list has strict membership.')
    print('The threshold checks condition on the saved baseline scores, including boosted scores.')
    print('Network validation uses the source and target conventions stated by the data provider.')
    print('These checks establish numerical agreement, without establishing real-time validity or a causal relationship.')

def check_distances(p,sets):
    dt=pd.read_csv(res/'central_distance.csv',parse_dates=['date'])
    assert not dt.duplicated(['comparison','h','base','network','date']).any()
    values=[]
    for r in dt.itertuples(index=False):
        if r.comparison=='print-revised':
            left=sets['print',r.h,r.base,r.network,r.date]
            right=sets['matched',r.h,r.base,r.network,r.date]
        else:
            other={'border-commuting':'commute','border-joint':'joint'}[r.comparison]
            left=sets['main',r.h,r.base,'border',r.date]
            right=sets['main',r.h,r.base,other,r.date]
        values.append(5-np.minimum(left,right).sum())
    close(values,dt.slots.to_numpy())
    print(f'Reconstructed {len(values):,} central-list differences from the overlap in allocated shares.')
    table=pd.read_csv(res/'paired_vintage_errors.csv')
    for r in table.itertuples(index=False):
        d=p[(p.h==r.h)&(p.date>="2020-01-01")]
        x=d[d["sample"]==r.training_and_inputs].set_index(['date','state'])[r.base]
        y=d[d["sample"]==r.target].set_index(['date','state']).target
        residual=x-y
        assert len(residual)==n*60 and not residual.isna().any()
        close([np.sqrt(residual.pow(2).mean()),residual.abs().mean()],[r.rmse,r.mae])
    print(f'Cross-checked {len(table)} matched-vintage forecast comparisons.')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        links,div=networks()
        panel=pd.read_csv(res/'new_panel.csv',parse_dates=['date'],float_precision='round_trip',low_memory=False)
        thresholds=pd.read_csv(res/'new_threshold.csv',parse_dates=['date'],float_precision='round_trip',low_memory=False)
        verify_panel(panel,links,div)
        verify_thresholds(panel,thresholds)

