"""Rebuild Figure 3 after running replay29.py and decompose30.py."""
from pathlib import Path
import sys,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
dest=Path(sys.argv[2]) if len(sys.argv)>2 else p
r=json.loads((p/'decomposition.json').read_text())
ink='#142E42'; colors=['#006D63','#443781']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#A1B0BA','text.color':ink,'xtick.color':ink,'ytick.color':ink,'ytick.major.size':0,'svg.fonttype':'none','svg.hashsalt':'autogain30'})
fig=plt.figure(figsize=(9.3,4.06))
ax=fig.add_axes([.278,.237,.445,.73])
ax.set_ylim(-.65,5.05)
ax.set_xlim(-19,10)
ax.set_yticks([4,2.04,.18],['All questions  (191)   ','No valid box  (69)   ','Valid box  (122)   '])
ax.set_xticks([-15,-10,-5,0,5,10])
ax.grid(axis='x',color='#dce3e8',lw=.75)
ax.axvline(0,color=ink,lw=1.2)
ax.axhline(3.02,xmin=-.56,xmax=1.59,clip_on=False,color='#c1cdd6',lw=.8)
ax.text(1.05,4.83,'Change [95% CI], pp',fontsize=10.5,weight='bold',transform=ax.get_yaxis_transform())
for i,m in enumerate(('qwen','smol')):
 for name,y in zip(('all','missing','valid'),(4,2.04,.18)):
    v,lo,hi=r[m][name]['contribution']
    y+=.32 if i==0 else -.32
    ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],marker=['o','s'][i],ms=6.4,capsize=3,color=colors[i],lw=1.7)
    ax.text(1.05,y,f'{v:.2f}  [{lo:.2f}, {hi:.2f}]'.replace('-','−'),transform=ax.get_yaxis_transform(),va='center',color=colors[i],fontsize=10.7)
fig.text(.50,.112,'Change in native-detail gain, predicted minus reference (pp)',ha='center',fontsize=10.4)
fig.legend(handles=[Line2D([],[],ls='',marker=m,color=c,label=t) for m,c,t in zip(['o','s'],colors,['Qwen2.5-VL-3B','SmolVLM2-2.2B'])],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.012),handletextpad=.3)
for ext in ['svg','png']: fig.savefig(dest/('localization_gain.'+ext),dpi=360,metadata={'Date':None} if ext=='svg' else None)

