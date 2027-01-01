"""Is reordering distinctive to the actual geography? Relabel all links and reprofile."""
from networks import *
F,x,y,T=prepare('SA',1)
d=pd.read_csv(out/'SA1.csv')
base=d[['D','B']].values.T
Y=d.target.values
S=180*48
nulls=[('observed',np.arange(48))]+[(k,v) for k,v in variants() if k=='within']
rows=[]
def shares(mat):
 mat=np.round(mat,9)
 q=np.sort(mat,axis=1)[:,[-5],:]
 up=mat>q;eq=mat==q
 return up+eq*((5-up.sum(1,keepdims=True))/eq.sum(1,keepdims=True))
for a in range(0,len(nulls),36):
 part=nulls[a:a+36]
 G=np.stack([U[np.ix_(p,p)] for _,p in part])
 z=(x[None,:,:]@G.transpose(0,2,1)).reshape(len(G),-1).T
 allres=[]
 for yr,k,v in blocks(T,1):
  f=F[:k];psi=np.linalg.solve(f.T@f,f.T@z[:k]);allres.append(z[v]-F[v]@psi)
 res=np.vstack(allres)
 for m,m0 in zip(['D','B'],base):
  z1=res[:S];r=Y[:S]-m0[:S]
  ss=np.sum(z1**2,axis=0);b=(r@z1)/ss;rss=np.sum((r[:,None]-z1*b)**2,axis=0)
  rad=np.sqrt(.001*rss/ss)
  L=(m0[S:,None]+b*res[S:]-rad*res[S:]).reshape(60,48,-1)
  H=(m0[S:,None]+b*res[S:]+rad*res[S:]).reshape(60,48,-1)
  sl=shares(L);sh=shares(H)
  replaced=np.abs(sl-sh).sum(axis=1)/2
  met=np.abs(np.sum((sl-sh)*Y[S:].reshape(60,48,1),axis=1)/5)
  for j,(kind,p) in enumerate(part):
   rows.append([m,kind,a+j,b[j],rad[j],sum(replaced[:,j]>1e-8),replaced[:,j].mean(),met[:,j].mean(),(met[:,j]>=.1-1e-9).sum()])
df=pd.DataFrame(rows,columns=['base','type','draw','center','radius','months','replaced','impact','large'])
save(df,'commute_null')
print(df.groupby(['base','type'])[['months','replaced','impact','large']].quantile([.05,.5,.95]).round(4).to_string())
for b in ['D','B']:
 r=df.query('base==@b and type=="observed"').iloc[0]
 for k in ['within']:
  v=df[(df["base"]==b)&(df["type"]==k)]
  print(b,k,'equal or more',(v.months>=r.months).sum(),(v.replaced>=r.replaced-1e-8).sum(),(v.impact>=r.impact-1e-9).sum())

