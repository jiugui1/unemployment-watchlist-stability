"""Retrospective stress tests. No re-selection of predictive winners."""
from run import *
def report(h):
 d=pd.read_csv(out/f'SA{h}.csv')
 pl=d.pivot(index='date',columns='state',values='target')[order]
 y=pl.to_numpy()
 M=lambda s:d[s].to_numpy().reshape(-1,N)
 years=pd.to_datetime(pl.index).year.to_numpy()
 z=M("z");r=y-M("D")
 zz=(z*z).sum(1);zr=(z*r).sum(1); rr=(r*r).sum(1)
 active=np.ones(len(zz))
 fp=pd.read_csv(out/'fits.csv').query("series=='SA' and h==@h")
 var=np.repeat(fp.train_sd.to_numpy()**2,12)*N
 rows=[]
 for k,w in [('unweighted',active),('no_max_z',active*(zz<np.max(zz))),('no_2020',active*(years!=2020)),('no_2020_21',active*((years<2020)|(years>=2022))),('cap',np.minimum(1,var/zz)),('uniform_signal',1/zz)]:
  a=zz@w;b=(zr@w)/a;loss=rr@w-a*b*b
  leverage=zz*w/a
  rows.append([k,h,b,100*b*b*a/loss,np.sqrt(.01*loss/a),leverage.max(),1/(leverage@leverage)])
 print(pd.DataFrame(rows).round(6).to_string(index=False))
 den=zz.sum()-zz;num=zr.sum()-zr
 leverage=zz/zz.sum()
 save(pd.DataFrame({'month':pl.index,'signal_ss':zz,'cross':zr,'base_ss':rr,'leverage':leverage,'b_without':num/den,'cap':np.minimum(1,var/zz)}),f'influence{h}')
 nonzero=abs(z)>1e-10;ratio=(r[nonzero]/z[nonzero]);weights=abs(z[nonzero]);ix=np.argsort(ratio)
 bq=ratio[ix][np.searchsorted(weights[ix].cumsum(),weights.sum()/2)]
 print('MAE',h,bq, 'top leverage',pl.index[zz.argmax()])
 save(pd.DataFrame(rows,columns=['case','h','b','gap','radius1','max','effective']),'sensitivity'+str(h))
 # Mean actual increase in the k review slots. Fractional tie allocation.
 def alloc(Y,k):
  Y=np.round(Y,9)
  Q=np.sort(Y,axis=1)[:,[-k]]
  hi=(Y>Q);tie=(Y==Q)
  return (hi+tie*(k-hi.sum(1,keepdims=True))/tie.sum(1,keepdims=True))
 rows=[]
 for k in [3,5,10]:
  perfect=alloc(y,k);control=alloc(M('D'),k)
  for c in ['P','L','C','D','G','B','BG']:
   picked=alloc(M(c),k)
   changed=.5*abs(picked-control).sum(1)
   for t,date in enumerate(pl.index):
    rows.append([date,k,c,changed[t],picked[t]@y[t]/k,(perfect[t]-picked[t])@y[t]/k])
 df=pd.DataFrame(rows,columns=['month','k','model','changes','mean','regret'])
 save(df,'review'+str(h))
 for m in ['D','G','B','BG']:
  v=df.query('k==5 and model==@m');print(m,(v.changes>1e-7).sum(),v.changes.sum(),v.regret.mean(),v['mean'].mean())
 # How often does the membership of a five-state list depend on a nearly equivalent coefficient?
 # Extreme points certify variation (or constancy) for linear scores with no boundary ties.
 band=[]
 for period,mask in [('all',years>0),('early',years<2020),('other',(years<2020)|(years>=2022))]:
  a,b,mm,gap=profile(r[mask],z[mask])
  for budget in [.0001,.001,.01]:
   low=b-np.sqrt(budget*mm/a);high=2*b-low
   for k in [3,5,10]:
    lo=alloc((M('D')+low*z)[mask],k);hi=alloc((M('D')+high*z)[mask],k)
    changes=abs(lo-hi).sum(1)/2
    band.append([h,period,budget,k,low,high,mask.sum(),(changes>1e-7).sum(),changes.mean()])
 bb=pd.DataFrame(band,columns=['h','period','budget','k','lo','hi','months','n_switch','avg_replaced']);save(bb,'lists'+str(h));print(bb.query('k==5').round(5).to_string(index=False))
 # Annual refits dropping pandemic observations and training windows with just the last ten years.
 F,x,y,T=prepare('SA',h);Z=(x@W.T).ravel()
 other=[]
 for yr,k,v in blocks(T,h):
  dates=np.repeat(T.year.to_numpy(),N)[:k]
  for branch,m in [('base',dates>0),('omit_targets',~np.isin(dates,[2020,2021])),('omit_history',~np.isin(dates,[2020,2021,2022])),('recent',np.arange(k)>=k-120*N)]:
   data=np.column_stack((F,Z));co=proj(data[:k][m],y[:k][m])
   bg=proj(F[:k][m],y[:k][m]);e1=y[v]-data[v]@co;e2=y[v]-F[v]@bg
   other.append([h,yr,branch,co[-1],score(e1),score(e2)])
 memo=pd.DataFrame(other,columns=['h','year','branch','slope','G','D']);save(memo,'refits'+str(h))
 print(memo.query('year>=2022').groupby('branch').mean().round(6).to_string())
for h in (1,3):report(h)

