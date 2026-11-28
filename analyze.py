from pathlib import Path
import numpy as np,pandas as pd,json,itertools,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from study import allocation,tariff
from redraw_figure3 import redraw_figure3
W=Path(__file__).parent;F=W/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.labelsize':8,
 'axes.titlesize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.6,'lines.linewidth':.9,'savefig.bbox':'tight','savefig.pad_inches':.035})
COL=['#0072B2','#D55E00','#009E73']
def save(fig,name):
    fig.savefig(F/(name+'.pdf'));fig.savefig(F/(name+'.svg'));fig.savefig(F/(name+'.png'),dpi=450);plt.close(fig)
def load(folder):return json.load(open(W/folder/'summary.json'))
sites={s:load(f'site{s}_base') for s in [1,2,3]}
sens={k:load('site1_'+k) for k in ['flat','low','base','high','lowrate','highrate']}
mech=load('mechanism');out={'sites':sites,'sensitivity':sens,'mechanism':mech}

# Paired resampling of entire five-day evaluation weeks; the interval is descriptive.
rng=np.random.default_rng(20261126)
boot={}
for site,s in sites.items():
    folder=W/f'site{site}_base';arr=[]
    for code in [f'{i:03b}' for i in range(8)]:
        df=pd.read_csv(folder/(code+'_days.csv'));arr.append(df.groupby('pid',sort=True).total.sum().to_numpy())
    arr=np.array(arr);n=arr.shape[1];draw=rng.integers(0,n,(2000,n));sample=arr[:,draw].sum(axis=2)
    phis=np.zeros((3,2000))
    for a,bit in enumerate([2,1,0]):
        for i in range(8):
            if i&(1<<bit):continue
            k=i.bit_count();weight=math.factorial(k)*math.factorial(2-k)/6
            phis[a]+=weight*(sample[i|(1<<bit)]-sample[i])
    reduction=100*(sample[0]-sample[7])/sample[0]
    savings=-100*phis/sample[0]
    boot[site]={'reduction_interval':np.quantile(reduction,[.025,.975]).tolist(),
        'phi_savings_pct_intervals':np.quantile(savings,[.025,.975],axis=1).T.tolist()}
out['week_resampling']=boot

base=sites[1];a=base['allocation'];start=a['baseline']/1000
fig,ax=plt.subplots(figsize=(3.45,2.05));x=np.arange(5)
ax.bar(0,start,color='#777777',width=.62)
cur=start
for i,(phi,col) in enumerate(zip(a['phi'],COL),1):
    nxt=cur+phi/1000;ax.bar(i,abs(phi)/1000,bottom=min(cur,nxt),color=col,width=.62)
    ax.plot([i-1+.31,i-.31],[cur,cur],c='#777777',lw=.55)
    ax.text(i,(cur+nxt)/2,f'{phi/1000:.2f}',ha='center',va='center',fontsize=7,
        bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=.3));cur=nxt
ax.bar(4,a['full']/1000,color='#777777',width=.62)
ax.text(0,start+1,f'{start:.2f}',ha='center',fontsize=7)
ax.text(4,a['full']/1000+1,f'{a["full"]/1000:.2f}',ha='center',fontsize=7)
ax.set_xticks(x,['Daily B','Forecast\nsource X','Storage\nboundary Y','Rolling\nupdate Z','Rolling C'])
ax.set_ylabel('Total cost (kEUR)');ax.set_ylim(300,380);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.tight_layout(pad=.4);save(fig,'figure2_attribution')

out['representative_week']=redraw_figure3(W)

fig,axs=plt.subplots(3,1,figsize=(3.45,3.6))
groups=[([sites[s] for s in [1,2,3]],['Site 1','Site 2','Site 3'],'(a) Site comparison'),
        ([sens[k] for k in ['flat','low','base','high']],['Flat','Low','Base','High'],'(b) Mean-matched tariff spread'),
        ([sens[k] for k in ['lowrate','base','highrate']],['0.25 / 0.75','0.5 / 1.5','1 / 3'],'(c) Adjustment rates alpha / beta')]
for ax,(sums,labels,title) in zip(axs,groups):
    vals=np.array([-100*np.array(s['allocation']['phi'])/s['allocation']['baseline'] for s in sums]);pos=np.zeros(len(vals));neg=pos.copy()
    for j,(lab,col) in enumerate(zip(['Forecast X','Boundary Y','Update Z'],COL)):
        bottom=np.where(vals[:,j]>=0,pos,neg)
        ax.bar(np.arange(len(vals)),vals[:,j],bottom=bottom,color=col,width=.55,label=lab,hatch=['','//','..'][j],edgecolor='white',linewidth=.35)
        pos+=np.maximum(vals[:,j],0);neg+=np.minimum(vals[:,j],0)
    ax.plot(np.arange(len(vals)),vals.sum(axis=1),'k_',ms=10,mew=1.2)
    if ax is axs[0]:
        intervals=np.array([boot[s]['reduction_interval'] for s in [1,2,3]])
        totals=vals.sum(axis=1)
        ax.errorbar(np.arange(3),totals,yerr=np.array([totals-intervals[:,0],intervals[:,1]-totals]),
            fmt='none',ecolor='black',elinewidth=.65,capsize=2)
    ax.set_xticks(np.arange(len(vals)),labels);ax.set_title(title,loc='left',pad=3)
    ax.axhline(0,color='black',lw=.5);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axs[0].legend(ncol=3,loc='upper left',frameon=False,bbox_to_anchor=(-.04,1.48),columnspacing=.6)
axs[1].set_ylabel('Attributed savings / baseline cost (%)')
fig.tight_layout(pad=.4,h_pad=1.2);save(fig,'figure4_robustness')

# Exact accounting identity for mixed-source emergency differences.
full=np.load(W/'site1_base/111_trace.npz')['values'];prices=tariff()[None,:]
def physical(tt):
    L,G,ba,c,d,u=(tt[:,j,:] for j in [0,1,5,6,7,9]);curt=G+d+ba+u-L-c
    return dict(charge=float((prices*c).sum()),discharge=float((prices*d).sum()),
        purchase=float((prices*ba).sum()),curtail=float((prices*curt).sum()),emergency=float((prices*u).sum()))
pf=physical(full);mechanical={}
for name in ['mixed_EP','mixed_PE']:
    pp=physical(np.load(W/f'mechanism/{name}_trace.npz')['values'])
    terms={k:pp[k]-pf[k] for k in pp}
    assert abs(terms['charge']-terms['discharge']-terms['purchase']+terms['curtail']-terms['emergency'])<1e-7
    mechanical[name]=terms
out['mixed_balance_decomposition']=mechanical
out['null_update_difference_legacy']=mech['raw_P_roll']['total']-mech['raw_P_day']['total']
out['null_update_difference_fixed']=sites[1]['cells']['011']['total']-sites[1]['cells']['010']['total']
out['lex_tolerance_spread']=abs(mech['lex_loose_C']['total']-mech['lex_tight_C']['total'])
out['conditional_update_pct']=100*(base['cells']['110']['total']-base['cells']['111']['total'])/base['cells']['110']['total']
out['highrate_conditional_update_pct']=100*(sens['highrate']['cells']['110']['total']-sens['highrate']['cells']['111']['total'])/sens['highrate']['cells']['110']['total']
out['mixed_C']=base['cells']['111']
json.dump(out,open(W/'analysis.json','w'),indent=2)
print('Reduction',[(s,sites[s]['allocation']['reduction_pct']) for s in sites])
print('Resampling',boot)
print('Null legacy/fixed',out['null_update_difference_legacy'],out['null_update_difference_fixed'])
print('Conditional update',out['conditional_update_pct'],'Highrate',out['highrate_conditional_update_pct'])
print('Mixed accounting',mechanical)
