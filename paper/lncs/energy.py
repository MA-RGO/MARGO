"""Reproduce the figure from main_clean, Tables 8 and 22."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
sets=[8,12,16,20,24]
# Local CPU, helper CPU, MEC radio, helper radio. Each pair is greedy then MARGO.
pairs=np.array([[1536.8,1496.4,1338.8,1326.1,211.9,229.6,16.8,16.6],
[1513.6,1490.8,1405.3,1399.4,270.2,283.3,17.3,17.2],
[1591.4,1518.5,1236.8,1219.3,226.9,255.7,15.6,15.3],
[1912.7,1785.1,1161.8,1144.9,189.3,218.5,14.5,14.3],
[1532.7,1502.8,1414.7,1408.9,268.9,285.7,17.5,17.4]])
delta=pairs[:,1::2]-pairs[:,::2]
cpu=delta[:,:2].sum(1)
radio=delta[:,2:].sum(1)
net=np.array([3068.7,3190.7,3008.9,3162.8,3214.9])-np.array([3104.3,3206.3,3070.6,3278.3,3233.8])
print(cpu,radio,net,cpu.mean(),radio.mean(),net.mean())
assert np.max(abs(cpu+radio-net))<.31
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(4.78,2.38),layout='constrained')
y=np.arange(5)
ax.barh(y,cpu,height=.5,color='#82bbc7',label='Vehicle CPUs')
ax.barh(y,radio,height=.5,color='#f2bd78',hatch='///',edgecolor='#92531f',linewidth=.25,label='Radio links')
ax.scatter(net,y,c='#132c42',marker='D',s=17,zorder=4,label='Total change')
for i,n in enumerate(net): ax.text(n-5,i,f'−{abs(n):.1f}',va='center',ha='right',color='#061e32',fontsize=7.6,fontweight='bold')
ax.set(yticks=y,yticklabels=[f'Set {s}' for s in sets],xlim=(-160,42),xticks=[-150,-120,-90,-60,-30,0,30],xlabel='Change in energy per DAG (MARGO − greedy, J)')
ax.invert_yaxis()
ax.axvline(0,color='#132c42',lw=.8)
ax.set_axisbelow(True)
ax.grid(axis='x',color='.9')
ax.tick_params(axis='y',length=0)
h,l=ax.get_legend_handles_labels()
ax.legend([h[j] for j in (1,2,0)],[l[j] for j in (1,2,0)],loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False,handlelength=1.5)
for ext in ['pdf','png']:fig.savefig(Path(__file__).with_name('energy.'+ext),dpi=185)
