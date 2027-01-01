"""Regenerate the three public aggregate performance plots (no model/data access).
Requires matplotlib, pandas and numpy; existing figure files are overwritten.
Diagram sources are .dot files (Graphviz). This does not reproduce model scores.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parents[1]
docs=root/"docs"/"publication"
out=docs/"results"
fig=docs/"figures"
b=pd.read_csv(out/"independent_online_summary.csv")
g=pd.read_csv(out/"independent_normal_by_strategy.csv")
agg=pd.read_csv(out/"independent_fault_by_type.csv")
hist=pd.read_csv(out/"historical_benchmark.csv")
names={1:"Aeration",2:"Back pressure",3:"Substrate feed",4:"Base flow",5:"Coolant flow"}
# Plots from aggregate observed data, not underlying trajectories.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#334155','xtick.color':'#334155','ytick.color':'#334155','text.color':'#10243b','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.titleweight':'bold'})
palette={'raw_dense':'#2663a6','vote_and':'#008b80','recipe':'#99a8ba'}
labels={'raw_dense':'Raw dense AE','vote_and':'AND confirmation','recipe':'Recipe diagnostic'}
def finish(f,name):
 f.savefig(fig/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.2)
 f.savefig(fig/(name+'.svg'),bbox_inches='tight',pad_inches=.2)
 plt.close(f)
f,ax=plt.subplots(figsize=(10,5)); x=np.arange(5); width=.24
for j,k in enumerate(labels):
 d=agg[agg.candidate.eq(k)].sort_values('fault_code')
 y=d.new_alarm_events/d.events
 bars=ax.bar(x+(j-1)*width,y,width,color=palette[k],label=labels[k])
 ax.bar_label(bars,labels=[f'{n}/{t}' for n,t in zip(d.new_alarm_events,d.events)],padding=3,fontsize=10)
ax.set_xticks(x,list(names.values())); ax.set_ylim(0,1.16); ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Fault events with new alarm');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,frameon=False);ax.set_title('Independent fault detection by disturbance type',loc='left',pad=13)
finish(f,'fault-detection')
f,axes=plt.subplots(1,2,figsize=(11.5,4.8)); x=np.arange(3);groups=['recipe','operator','pat']
for ax,metric,goal,ylab in [(axes[0],'episodes_per_100h',1,'Episodes per 100 eligible hours'),(axes[1],'alert_row_fraction',.01,'Eligible normal observations in alert')]:
 for j,k in enumerate(['raw_dense','vote_and']):
  d=g[g.candidate.eq(k)].set_index('group').loc[groups]
  yy=d[metric].to_numpy()
  bars=ax.bar(x+(j-.5)*.32,yy,.30,color=palette[k],label=labels[k])
  for bar,val in zip(bars, yy):
   lift=max(val,goal) if abs(val-goal)<(0.12 if metric=='episodes_per_100h' else .0025) else val
   ax.annotate(f'{val:.2f}' if metric=='episodes_per_100h' else f'{val:.2%}',(bar.get_x()+bar.get_width()/2,lift),xytext=(0,4),textcoords='offset points',ha='center',va='bottom',fontsize=9)
 ax.axhline(goal,color='#b45309',ls='--',lw=1.7,label='Research limit')
 ax.set_xticks(x,['Recipe','Operator','PAT']);ax.set_ylabel(ylab);ax.set_ylim(0,3.0 if metric=='episodes_per_100h' else .055)
 if metric=='alert_row_fraction':ax.yaxis.set_major_formatter(PercentFormatter(1))
 ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
f.suptitle('Normal-operation alarm burden by strategy',x=.065,y=.98,ha='left',fontweight='bold',fontsize=16)
handles,leg=axes[0].get_legend_handles_labels();f.legend(handles,leg,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.0));f.subplots_adjust(bottom=.19,top=.86,wspace=.37)
finish(f,'strategy-alarm-burden')
f,axes=plt.subplots(1,2,figsize=(10.5,4.5)); x=np.arange(2)
for ax,metric,goal,ylab in [(axes[0],'episodes_per_100h',1,'Episodes per 100 eligible hours'),(axes[1],'alert_row_fraction',.01,'Eligible normal observations in alert')]:
 col='normal_'+metric
 for j,(name,d,color) in enumerate([('Historical',hist,'#a5b4c7'),('Independent',b,'#2663a6')]):
  vals=d.set_index('candidate').loc[['raw_dense','vote_and'],col]
  bars=ax.bar(x+(j-.5)*.32,vals,.30,color=color,label=name);ax.bar_label(bars,labels=[f'{v:.2f}' if metric=='episodes_per_100h' else f'{v:.2%}' for v in vals],padding=3,fontsize=10)
 ax.axhline(goal,color='#b45309',ls='--',lw=1.5,label='Research limit')
 ax.set_xticks(x,['Raw dense AE','AND confirmation']);ax.set_ylabel(ylab);ax.set_ylim(0,2.3 if metric=='episodes_per_100h' else .032)
 if metric=='alert_row_fraction':ax.yaxis.set_major_formatter(PercentFormatter(1))
 ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
f.suptitle('Alarm burden increased on the independent cohort',x=.065,y=.98,ha='left',fontweight='bold',fontsize=15)
h,l=axes[0].get_legend_handles_labels();f.legend(h,l,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,0));f.subplots_adjust(bottom=.19,top=.85,wspace=.37)
finish(f,'historical-vs-independent')
