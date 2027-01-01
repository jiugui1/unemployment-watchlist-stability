from run import *
rows=[];losses=[];hits=[]
def places(x,k):
 x=np.round(x,9)
 v=np.sort(x,axis=1)[:,[-k]]
 hi=x>v;eq=x==v
 return hi+(k-hi.sum(1,keepdims=True))*eq/eq.sum(1,keepdims=True)
for h in [1,3]:
 df=pd.read_csv(out/f'SA{h}.csv')
 start=pd.Timestamp('2020-01-01')-pd.DateOffset(months=h)
 # Calibration targets up to and including the first new forecast origin.
 ref=df[pd.to_datetime(df.date)<=start]
 a,b,L,gap=profile((ref.target-ref.D).values,ref.z.values)
 print(h,len(ref)//48,a,b,L,gap)
 v=df[df.date>='2020-01-01']
 def M(name):return v[name].values.reshape(-1,N)
 base=M('D');sig=M('z');y=M('target')
 for tol in [.0001,.001,.01]:
  rad=np.sqrt(tol*L/a);lo=b-rad;hi=b+rad
  p1=base+lo*sig;p2=base+hi*sig
  for k in (3,5,10):
   l=places(p1,k);u=places(p2,k)
   sw=np.abs(l-u).sum(1)/2
   # Tied slots are shared evenly. The endpoint token thus tracks the full allocation.
   for i,date in enumerate(v.date.unique()):
    out1=l[i]@y[i]/k;out2=u[i]@y[i]/k
    rows.append([h,date,tol,k,lo,hi,sw[i],out1,out2,score(p1[i]-y[i]),score(p2[i]-y[i])])
    if tol==.001 and k==5:
     for j in range(N):hits.append([h,date,order[j],p1[i,j],p2[i,j],y[i,j],l[i,j],u[i,j]])
   for sy,mask in [('all',np.ones(len(y),bool)),('crisis',np.arange(len(y))<24),('later',np.arange(len(y))>=24)]:
    losses.append([h,k,tol,sy,lo,hi,mask.sum(),np.sum(sw[mask]>1e-8),sw[mask].mean(),score((p1-y)[mask]),score((p2-y)[mask]),np.mean((l*y)[mask].sum(1)/k),np.mean((u*y)[mask].sum(1)/k)])
df=pd.DataFrame(losses,columns=['h','k','budget','window','lo','hi','months','changed','average','rmse_L','rmse_H','case_L','case_H'])
save(df,'transfer');save(pd.DataFrame(rows,columns=['h','date','budget','k','lo','hi','different','case_L','case_H','rmse_L','rmse_H']),'transfer_months')
save(pd.DataFrame(hits,columns=['h','date','state','forecast_L','forecast_H','actual','attention_L','attention_H']),'transfer_lists')
print(df.query("(window=='all' and (budget==0.001 or k==5)) or (budget==.001 and k==5)").round(5).to_string(index=False))

