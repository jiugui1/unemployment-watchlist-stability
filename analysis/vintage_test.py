"""Hold each historical rate at its earliest available reported value.
Compare with an identically truncated and masked revised panel.
The calibrated network slopes are frozen on the first issue date of the evaluation.
"""
from networks import *
a=pd.read_csv('vintages/preliminary.csv',parse_dates=['date','release_date'])
assert len(a)==48*264
actual=a.pivot(index='date',columns='state',values='value')[order]
assert not actual.isna().any().any()
assert (actual.index==pd.date_range('2003-01','2024-12',freq='MS')).all()
release=a.groupby('date').release_date.min()
assert release.is_monotonic_increasing and a.groupby('date').release_date.nunique().max()==1
assert release.index[release.duplicated()].tolist()==[pd.Timestamp('2013-10-01')]
rev=panel('UR').loc[actual.index]
print('Difference in prints and revised inputs',np.mean(abs((actual-rev).to_numpy())),(actual!=rev).sum().sum(),flush=True)
pieces=[]
for h in [1,3]:
    for s,r in [('print',actual),('matched',rev)]:
        v=fixed(s,h,r,True,first_year=2008)
        v['origin']=v.date-pd.DateOffset(months=h)
        for col in ('last_train','origin','date'):
            v[col+'_issued']=v[col].map(release)
        assert (v.last_train_issued<=v.origin_issued).all()
        mask=v.date_issued>v.origin_issued
        assert set(v.date[~mask])==({pd.Timestamp('2013-10-01')} if h==1 else set())
        v=v[mask].copy()
        start=v.origin_issued[v.date>='2020-01-01'].min()
        assert (v.loc[v.date<=pd.Timestamp('2020-01-01')-pd.DateOffset(months=h),'date_issued']<=start).all()
        print(s,h,len(v),v.date.min(),start,flush=True)
        pieces.append(v)
pairs=pd.concat(pieces,ignore_index=True)
pairs.to_csv(out/'vintage_panel.csv',index=False)
df=pd.concat([pd.read_csv(out/'base_panel.csv',parse_dates=['date','last_train']),pairs],ignore_index=True)
df.to_csv(out/'new_panel.csv',index=False)
all_thresholds(df)
v=pd.read_csv(out/'new_decisions.csv')
r=pd.read_csv(out/'new_threshold.csv')
# Magnitude of perturbations is counted in slots, departures counted once.
groups=['h','base','network','date']
rows=[]
for comparison in ['print-revised','border-commuting','border-joint']:
    if comparison=='print-revised':
        x=v[v['sample']=='print']; y=v[v['sample']=='matched'];k=groups
    else:
        v0=v[v['sample']=='main'];x=v0[v0.network=='border'];y=v0[v0.network==('commute' if comparison=='border-commuting' else 'joint')];k=['h','base','date']
    m=x.merge(y,on=k+['state'],validate='one_to_one')
    m['slots']=abs(m.central_x-m.central_y)/2
    for key,z in m.groupby(k):
        assert len(z)==48 and np.isclose(z.central_x.sum(),5) and np.isclose(z.central_y.sum(),5)
        rows.append([comparison,key[0],key[1],key[2] if len(k)==4 else 'main',key[-1],z.slots.sum()])
z=pd.DataFrame(rows,columns=['comparison','h','base','network','date','slots'])
z.to_csv(out/'central_distance.csv',index=False)
z['changed']=z.slots>1e-8
print(z.groupby(['comparison','h','base','network']).agg({'slots':'mean','changed':'sum'}).to_string())
# Shared outcome for the print-vs-revised comparison, for descriptive use only.
a1=pairs[pairs['sample']=='print'];a2=pairs[pairs['sample']=='matched']
m=a1.merge(a2,on=['h','date','state'],validate='one_to_one')
aa=[]
for h,g in m[m.date>='2020-01-01'].groupby('h'):
    assert len(g)==60*48
    for b in ['D','B']:
        for source,c in [('print','_x'),('matched','_y')]:
            for target,t in [('print','_x'),('matched','_y')]:
                e=g[b+c]-g['target'+t]
                aa.append([h,b,source,target,score(e),abs(e).mean()])
pd.DataFrame(aa,columns=['h','base','training_and_inputs','target','rmse','mae']).to_csv(out/'paired_vintage_errors.csv',index=False)

