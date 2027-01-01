"""Geometric certificate (Fig. 8) and matched source contrasts (Fig. 9)."""
from pathlib import Path
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent;r=root/'results';o=root.parent/'paper/figures'
o.mkdir(exist_ok=True,parents=True)
blue='#254864';ink='#1A3444';teal='#116D71';red='#B14A28';grey='#556977';pale='#DFEEEB'
font='Arial' if any(z.name=='Arial' for z in font_manager.fontManager.ttflist) else 'DejaVu Sans'
mpl.rcParams.update({'font.family':font,'font.size':8.8,'axes.linewidth':.7,'axes.edgecolor':'#8393a1','text.color':ink,'xtick.color':grey,'ytick.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'xtick.major.size':3,'ytick.major.size':3,'mathtext.fontset':'dejavusans','svg.fonttype':'none','svg.hashsalt':'replay-R2','pdf.fonttype':42})
def save(f,name):
 for ext in ['png','pdf','svg']:
  f.savefig(o/(name+'.'+ext),dpi=420,facecolor='white',**({'metadata':{'CreationDate':None}} if ext=='pdf' else {}))
 f.savefig(o/(name+'_proof.png'),dpi=155)
 plt.close(f)
def title(ax,name):ax.text(0,1.09,name,transform=ax.transAxes,weight='bold',size=9.5)
d=pd.read_csv(r/'new_panel.csv',low_memory=False)
q=pd.read_csv(r/'new_threshold.csv')
v=d[(d['sample']=='main')&(d.h==1)]
t=v[v.date=='2020-07-01'].set_index('state')
Z=v[v.date<'2020'][['border','commute']].to_numpy()
A=Z.T@Z/len(Z)
case=q[(q['sample']=='main')&(q.h==1)&(q.base=='D')&(q.network=='joint')&(q.date=='2020-07-01')].iloc[0]
assert case.inside=='MD' and case.outside=='CO'
b=np.array([case.coefficient,case.coef2]);w=np.array([case.witness,case.witness2])
def gap(z):
 return (t.loc['MD','D']-t.loc['CO','D'])+np.asarray(z)@(t.loc['MD',['border','commute']].to_numpy(float)-t.loc['CO',['border','commute']].to_numpy(float))
assert abs(gap(w))<1e-10 and gap(b)>0
theta=np.linspace(0,2*np.pi,501)
unit=np.linalg.solve(np.linalg.cholesky(A).T,np.stack([np.cos(theta),np.sin(theta)]))
f=plt.figure(figsize=(6.20,3.07))
ax,ab=[f.add_axes(box) for box in [(.101,.18,.371,.635),(.622,.18,.35,.635)]]
title(ax,'a   Two spatial coefficients');title(ab,'b   The first tie')
disk=b[:,None]+unit*np.sqrt(.001*case.minimum)
ax.fill(*disk,color=pale,ec=teal,lw=1.15)
ax.plot(*(b[:,None]+unit*np.sqrt(.01*case.epsilon_percent*case.minimum)),color=teal,lw=1.1,ls='--')
ax.plot([b[0],w[0]],[b[1],w[1]],c=ink,lw=1.0)
u=np.linspace(-.28,.105);c=gap([0,0]);a1=gap([1,0])-c;a2=gap([0,1])-c
ax.plot(u,-(c+a1*u)/a2,lw=1.3,c=red)
ax.set(xlim=(-.248,.078),ylim=(-.03,.3),xticks=[-.2,-.1,0],yticks=[0,.1,.2,.3],xlabel='Border coefficient',ylabel='Commuting coefficient')
ax.scatter([b[0],w[0]],[b[1],w[1]],color=[blue,red],ec='white',lw=.6,s=26,zorder=4)
ax.annotate('Minimum',b,xytext=(-41,17),textcoords='offset points',fontsize=8.3,arrowprops={'arrowstyle':'-','lw':.65,'color':blue})
ax.annotate('Tie',w,xytext=(23,25),textcoords='offset points',color=red,fontsize=8.3,arrowprops={'arrowstyle':'-','lw':.65,'color':red})
ax.text(-.229,.025,'MD higher',color=teal,fontsize=8.2);ax.text(-.03,-.02,'CO higher',color=red,fontsize=8.2)
s=np.linspace(0,1.32,240);j=b+s[:,None]*(w-b)
ab.axhline(0,lw=.8,c=grey);ab.axvline(1,c=red,ls='--',lw=.85);ab.plot(s,gap(j),lw=1.7,c=blue)
ab.scatter([1],[0],color=red,s=21,zorder=5)
ab.text(.075,.08,'',transform=ab.transAxes)
ab.text(.03,.066,'First tie at\n%.4f%% extra MSE'%case.epsilon_percent,transform=ab.transAxes,color=red,fontsize=8.4)
ab.set(xlim=(0,1.35),xticks=[0,.5,1],xlabel='Fraction of step to tie',ylabel='MD minus CO score (pp)')
save(f,'joint')
c=pd.read_csv(r/'contrast_blocks.csv').query('block==12').set_index(['h','base'])
x=pd.read_csv(r/'crossed.csv').query('network=="border"').groupby(['h','base','change']).slots.mean().unstack()
f=plt.figure(figsize=(6.2,3.35))
ax,ab=[f.add_axes(box) for box in [(.151,.248,.355,.566),(.604,.248,.355,.566)]]
title(ax,'a   Change one source');title(ab,'b   Hold one component fixed')
keys=[(1,'D'),(1,'B'),(3,'D'),(3,'B')]
for ii,aa in enumerate([ax,ab]):
 aa.set_axisbelow(True);aa.grid(axis='x',color='#dde6e7',lw=.6)
 aa.set(xlim=(0,5),xticks=range(6),ylim=(-.55,3.55),yticks=range(4),xlabel='Mean slots replaced')
 aa.set_yticklabels(['3 mo.  B','3 mo.  D','1 mo.  B','1 mo.  D'] if ii==0 else [])
 aa.axhline(1.5,color='#bdcbd2',ls='--',lw=.6)
 for k,i in enumerate(keys):
  items=[c.loc[i,'vintage'],c.loc[i,'map_print'],c.loc[i,'map_revised']] if ii==0 else [x.loc[i,'inputs_print_fit'],x.loc[i,'fit_print_inputs']]
  for m,y in enumerate(items):
   h=3-k+(.18-m*.18 if ii==0 else .113-m*.226)
   aa.plot([0,y],[h,h],color=[red,teal,blue][m],lw=1.3)
   aa.scatter([y],[h],marker=['o','s','^'][m],color=[red,teal,blue][m],s=17,zorder=3)
for pos,lab,col,m in [(.067,'Data vintage',red,'o'),(.067,'Map, bulletin data',teal,'s'),(.336,'Map, revised data',blue,'^'),(.601,'Change inputs only',red,'o'),(.601,'Change fit only',teal,'s')]:
 y=.082 if lab in ['Data vintage','Change inputs only'] else .024
 f.add_artist(Line2D([pos],[y],transform=f.transFigure,marker=m,markersize=4,lw=0,color=col))
 f.text(pos+.015,y,lab,size=8.0,va='center')
save(f,'comparison')

