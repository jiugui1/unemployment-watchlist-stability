"""Fixed map measured before any evaluation year. No annual re-estimation of the map."""
from networks import *
T90=network('flows1990')
rows=[]
for h in [1,3]:
    F,x,y,times=prepare('SA',h)
    d=pd.read_csv(out/'base_panel.csv',parse_dates=['date'])
    d=d[(d.h==h)&(d['sample']=='main')].copy()
    Z=(x@T90.T).ravel();res=[]
    for yr,stop,v in blocks(times,h):
        res.append(Z[v]-F[v]@proj(F[:stop],Z[:stop]))
    d['old']=np.concatenate(res)
    for b in ['D','B']:
        a,v=calibrate(d,b,'old')
        rows.append(a)
a=pd.concat(rows,ignore_index=True)
a.to_csv(out/'historical.csv',index=False)
print(a.groupby(['h','base']).agg({'flag':'sum','slots':'mean','actual_gap':'mean','epsilon_percent':'median'}))
