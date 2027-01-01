from pathlib import Path
import os,sys
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch,Circle,FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib import font_manager
root=Path(__file__).resolve().parent; p=root/'results'
out=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'paper'/'figures'
out.mkdir(exist_ok=True,parents=True)
ink='#1A3444'; teal='#146C72'; coral='#B94D2C'; muted='#536777'; pal='#D4E7E4'; orange='#F5E2D9';light='#E3E9EB'
font='Arial' if any(i.name=='Arial' for i in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#84939C','axes.labelcolor':ink,'axes.titlecolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'xtick.major.size':3,'ytick.major.size':3,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans','axes.unicode_minus':True})
def save(f,n):
 f.canvas.draw()
 for i in ['pdf','svg','png']:
  f.savefig(out/(n+'.'+i),dpi=370 if i=='png' else 180,facecolor='white')
 f.savefig(out/(n+'_proof.png'),dpi=130,facecolor='white')
 plt.close(f)
def head(ax,s,y=1.075):
 ax.text(-.01,y,s,weight='bold',size=9.5,transform=ax.transAxes)
def bg(ax):
 ax.grid(axis='y',lw=.55,color=light);ax.set_axisbelow(True)
def arch():
 f=plt.figure(figsize=(6.2,3.05));ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,6.2),ylim=(0,3.05));ax.axis('off')
 def txt(x,y,s,fs=8.4,ha='left',bold=False,c=ink):
  ax.text(x,y,s,va='center',ha=ha,fontsize=fs,color=c,weight='bold' if bold else 'normal',linespacing=1.25)
 def ln(x1,y1,x2,y2,c=ink,w=1,ls='-'):
  ax.plot([x1,x2],[y1,y2],lw=w,color=c,ls=ls,solid_capstyle='round')
 def ar(x,y,u,v,c=muted):
  ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=9,lw=.95,color=c,shrinkA=0,shrinkB=0))
 txt(.09,2.85,'a   Monthly state update',9.4,bold=True);txt(2.22,2.85,'b   Historical loss',9.4,bold=True);txt(4.27,2.85,'c   Review capacity',9.4,bold=True)
 for t in [2.03,4.13]:ln(t,.84,t,2.56,light,.7)
 xy=np.array([[.65,2.18],[.30,1.87],[.83,1.67],[1.19,2.20],[1.56,1.82],[1.04,1.39],[.44,1.42]])
 for i,j in [(0,1),(1,2),(2,3),(2,0),(2,4),(2,5),(1,6),(4,5),(0,3),(3,4)]:ln(*xy[i],*xy[j],teal if i==2 or j==2 else '#ABC2C3',1)
 for i,(x,y) in enumerate(xy):ax.add_patch(Circle((x,y),.089,fc=coral if i==2 else teal if i not in (6,) else '#CCDBDF',ec='white',lw=.7))
 txt(.16,2.49,'Own, division and US lags',8.35)
 txt(1.02,1.06,'Residual neighbour signal',8.3,'center',True,teal)
 ar(1.75,1.85,2.23,1.85)
 xx=np.linspace(-1,1,200)
 ax.fill_between(3.12+xx*.7,1.41+.91*xx**2,1.41+.91*.57**2,where=abs(xx)<=.57,color=pal)
 ax.plot(3.12+.7*xx,1.41+.91*xx**2,color=teal,lw=1.6)
 ln(2.38,1.705,3.87,1.705,coral,.9,'--');txt(3.12,2.5,'Loss ceiling',8.4,'center',False,coral)
 for j,m in [(-1,'Low'),(1,'High')]:
  xx=3.12+j*.399;ln(xx,1.705,xx,1.25,muted,.7,':');txt(xx,1.09,m,8.4,'center',True)
 ar(3.9,1.85,4.31,1.85)
 for j,(x,lab,states) in enumerate([(4.70,'Low','CT MN NM WY MD'),(5.58,'High','CT MN NM WY CO')]):
  txt(x,2.51,lab,8.2,'center',True)
  for k,st in enumerate(states.split()):
   y=2.26-k*.30;ax.add_patch(Rectangle((x-.33,y-.118),.66,.24,fc=(orange if j else pal) if k==4 else '#E8EEF0',lw=0));txt(x,y,st,8,'center',k==4,coral if k==4 and j else teal if k==4 else ink)
 ln(.08,.77,6.12,.77,'#B9C8CB',.8)
 for a,b,lab,time,color in [(.10,1.92,'Initial estimation','1976–2004',muted),(2.1,4.03,'Set the slope range','2005–2019',teal),(4.21,6.1,'Apply frozen endpoints','2020–2024',coral)]:
  ln(a,.22,b,.22,color,2);txt((a+b)/2,.555,lab,8.3,'center',True,color);txt((a+b)/2,.37,time,8,'center')
 save(f,'framework')
def radius():
 df=pd.read_csv(p/'radii.csv')
 f,aa=plt.subplots(1,2,figsize=(6.2,2.74));f.subplots_adjust(left=.095,right=.972,top=.83,bottom=.23,wspace=.26)
 for h,ax in enumerate(aa,1):
  hor=2*h-1
  head(ax,['a   One month','b   Three months'][h-1]);bg(ax)
  ax.axvline(.1,ls=':',color=ink,lw=1.0)
  for m,c,label in [('D',teal,'Linear'),('B',coral,'Boosted')]:
   x=df.query("k==5 and h==@hor and base==@m").epsilon_percent.to_numpy()
   q=np.geomspace(1e-5,10,600)
   ax.step(q,(x[:,None]<q).sum(0),where='post',lw=1.7,c=c,label=label,ls='-' if m=='D' else '--')
   v=(x<=.1).sum();ax.scatter(.1,v,s=22,color=c,zorder=4,ec='white',lw=.6)
   ax.text(.062,v+3 if m=='D' else v-4,str(v),color=c,size=8,ha='right',va='center',weight='bold')
  ax.set(xscale='log',xlim=(1e-5,10),ylim=(-1,62),yticks=[0,15,30,45,60],xticks=[.00001,.001,.1,10],xticklabels=['0.00001','0.001','0.1','10'])
  ax.set_xlabel('Extra calibration MSE (%)',labelpad=4)
 aa[0].set_ylabel('Months with a change (of 60)');aa[1].legend(loc='upper left',bbox_to_anchor=(.0,.99),frameon=False,fontsize=8,borderaxespad=0.25)
 save(f,'radius')
def outcomes():
 df=pd.read_csv(p/'rank.csv')
 f,aa=plt.subplots(2,1,figsize=(6.2,3.35));f.subplots_adjust(left=.135,right=.982,top=.89,bottom=.13,hspace=.65)
 for ax,m,label,col in zip(aa,['D','B'],['a   Linear baseline','b   Boosted baseline'],[teal,coral]):
  d=df.query("h==1 and k==5 and base==@m and tol==0.001")
  x=np.arange(60)
  head(ax,label,1.115)
  for i in range(0,60,24):ax.axvspan(i-.5,i+11.5,color='#EFF3F4',zorder=0)
  for j in [1,2,3,4,5]:ax.axhline(j,lw=.45,color='#DBE5E7',zorder=.4)
  ax.bar(x,d.changed,width=.74,color=col,zorder=2)
  large=(d.gap.abs().values>=.1-1.e-9)
  ax.scatter(x[large],d.changed.to_numpy()[large]+.4,marker='D',color=ink,s=12,zorder=4)
  ax.set(ylim=(0,5.55),xlim=(-.5,59.5),yticks=[0,2,4,5],xticks=np.arange(5)*12+5.5,xticklabels=range(2020,2025));ax.tick_params(axis='x',length=0)
 aa[0].plot([],[],'D',color=ink,ms=3.6,label='Outcome gap of at least 0.1 pp')
 aa[0].legend(loc='lower right',bbox_to_anchor=(1,1.04),frameon=False,fontsize=8,borderaxespad=0,handlelength=.7)
 f.text(.041,.51,'Review slots replaced (of five)',rotation=90,ha='center',va='center',fontsize=9)
 save(f,'outcomes')
def influence():
 d=pd.read_csv(p/'influence1.csv');d['year']=d.month.str[:4].astype(int)
 f,aa=plt.subplots(1,2,figsize=(6.2,2.96),gridspec_kw={'width_ratios':[1.07,1]});f.subplots_adjust(left=.09,right=.967,top=.81,bottom=.21,wspace=.53)
 a,b=aa;head(a,'a   Weight in the loss curve',1.12);head(b,'b   Neighbour slope',1.12)
 di=d.nlargest(4,'leverage')
 val=list(100*di.leverage)+[100*(1-di.leverage.sum())]
 a.bar(range(5),val,color=[coral,teal,teal,teal,'#889EA9'],width=.68);bg(a)
 a.set(xticks=range(5),xticklabels=['May','Jun','Jul','Aug','Rest'],ylim=(0,62),yticks=[0,15,30,45,60],ylabel='Share (%)')
 a.set_xlabel('Target month in 2020 or rest',fontsize=8.5)
 for i,v in enumerate(val):a.text(i,v+1.2,'%.1f'%v,ha='center',fontsize=8)
 stats=pd.read_csv(p/'sensitivity1.csv');b.axvline(0,lw=.8,c='#98AEB7')
 for j in range(5):
  t=stats.iloc[j];y=4-j;x=t.b;r=t.radius1
  b.plot([x-r,x+r],[y,y],c=coral if j==0 else teal,lw=1.7);b.scatter(x,y,c=coral if j==0 else teal,s=23,zorder=5,ec='white',lw=.45)
 b.set_yticks(range(5),['Capped','Omit 2020–21','Omit 2020','Omit May','All months'])
 b.set(xlim=(-1.75,1.05),ylim=(-.5,4.5),xticks=[-1.5,-1,-.5,0,.5,1]);b.set_xlabel('Within 1% of minimum MSE',fontsize=8.5)
 save(f,'influence')
arch();radius();outcomes();influence()

