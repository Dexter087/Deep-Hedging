import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import FuncFormatter
report_dir=Path(__file__).resolve().parent; p=report_dir.parent.parent; out=report_dir/'figures'; out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':11,'figure.dpi':150,'savefig.bbox':'tight','legend.frameon':False,'font.family':'DejaVu Sans','axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
clr={'WW':'#8192a0','FFN':'#d47639','NTBN':'#197b8c','WW_HARD':'#344f72','WW_NTBN':'#d47639','WW_SOFTPLUS':'#197b8c'}
label={'WW':'Analytical WW','FFN':'FFN','NTBN':'NTBN','WW_HARD':'WW-hard','WW_NTBN':'WW-tanh','WW_SOFTPLUS':'WW-Softplus'}
def save(fig,name):
    fig.savefig(out/(name+'.pdf')); plt.close(fig)
z=np.linspace(-2,2,2001); beta=10
sig=lambda x:1/(1+np.exp(-x))
y=[np.clip(z,-1,1),np.tanh(beta*z),-1+(np.logaddexp(0,beta*(z+1))-np.logaddexp(0,beta*(z-1)))/beta]
d=[(np.abs(z)<1).astype(float),beta*(1-np.tanh(beta*z)**2),sig(beta*(z+1))-sig(beta*(z-1))]
fig,ax=plt.subplots(1,2,figsize=(7.5,3.05))
for a in ax:a.axvspan(-1,1,color='#e7f2f2',alpha=.8);a.set_xlabel('Previous holding, normalized ($z$)');a.set_xlim(-2,2)
for i,k in enumerate(['WW_HARD','WW_NTBN','WW_SOFTPLUS']):
    for a,data in zip(ax,[y,d]):a.plot(z,data[i],color=clr[k],lw=1.9,linestyle='--' if i==0 else '-',label=label[k].replace('WW-',''))
ax[0].set_title('(a) Executed holding');ax[0].set_ylabel('Normalized output');ax[1].set_title('(b) Local derivative');ax[1].set_ylabel('Derivative w.r.t. previous holding');ax[0].legend(loc='upper left',fontsize=8)
fig.tight_layout();save(fig,'clamp_geometry')
base=pd.read_csv(p/'analysis/tables/baseline_five_seed_summary.csv')
fig,ax=plt.subplots(1,2,figsize=(7.5,3.05),sharey=True)
for a,o in zip(ax,['european','lookback']):
    for m in ['WW','FFN','NTBN']:
        sub=base[(base.option==o)&(base.method==m)&(base.cost>0)].sort_values('cost'); x=sub.cost.to_numpy()*100; y=sub.price_spread_mean.to_numpy()*1e4; s=sub.price_spread_std.to_numpy()*1e4
        a.plot(x,y,label=label[m],color=clr[m],lw=2);a.fill_between(x,y-s,y+s,color=clr[m],alpha=.13,linewidth=0)
    a.set_xscale('log');a.set_title(o.capitalize());a.set_xlabel('Transaction fee (%)');a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
ax[0].set_ylabel('Price spread × $10^4$');ax[0].legend(fontsize=9,loc='upper left')
fig.tight_layout();save(fig,'baseline_sweep')
fig,ax=plt.subplots(2,2,figsize=(7.5,4.65),sharex=True)
root=next((p/'results').glob('paper_v2_legacy_28_convergence*'))
for i,o in enumerate(['european','lookback']):
  for j,c in enumerate(['0.0005530843701','0.006737946999']):
    a=ax[i,j];f=pd.read_csv(root/f'{o}_FFN_c{c}_seed42_lr0.001/history.csv').dropna(subset=['validation_loss']); threshold=f.validation_loss.iloc[-1]
    for m in ['FFN','NTBN']:
      df=pd.read_csv(root/f'{o}_{m}_c{c}_seed42_lr0.001/history.csv').dropna(subset=['validation_loss'])
      a.plot(df.epoch,(df.validation_loss-threshold)*1e4,color=clr[m],lw=1.2,label=m)
    a.axhline(0,color='#66717a',ls=':',lw=.9);a.set_title(f'{o.capitalize()} | {float(c)*100:.4f}%')
    a.set_xlim(0,1000)
    if i==1:a.set_xlabel('Epoch')
    if j==0:a.set_ylabel('Loss above FFN final × $10^4$')
ax[0,0].legend(fontsize=8);fig.tight_layout();save(fig,'convergence')
mat=pd.read_csv(p/'analysis/tables/matched_eight_method_summary.csv')
lr=pd.read_csv(p/'analysis/tables/learning_rate_summary.csv')
# Main table generated directly from audited rows
methods=['WW','FFN','NTBN','ZERO_HARD','ZERO_SOFT','WW_HARD','WW_NTBN','WW_SOFTPLUS']
names=['Analytical WW','FFN','NTBN','Zero-hard','Zero-tanh','WW-hard','WW-tanh','WW-Softplus']
rows=[]
for m,n in zip(methods,names):
    cells=[]
    for o in ['european','lookback']:
        for c in sorted(mat.cost.unique()):
            r=mat[(mat.option==o)&np.isclose(mat.cost,c)&(mat.method==m)].iloc[0]
            cells.append(f'{r.price_spread_mean*1e4:.3f} $\\pm$ {r.price_spread_std*1e4:.3f}')
    rows.append(n+' & '+' & '.join(cells)+r' \\')
(report_dir/'matched_rows.tex').write_text('\n'.join(rows)+'\n')
# Learning rate bar chart
fig,ax=plt.subplots(1,2,figsize=(7.5,3.0))
for a,c in zip(ax,sorted(lr.cost.unique())):
    for i,m in enumerate(['WW_HARD','WW_NTBN','WW_SOFTPLUS']):
        ss=lr[(lr.method==m)&np.isclose(lr.cost,c)].sort_values('lr')
        a.bar(np.arange(2)+(i-1)*.24,ss.price_spread_mean*1e4,.24,yerr=ss.price_spread_std*1e4,capsize=2,color=clr[m],label=label[m])
    a.set_xticks([0,1],['0.001','0.01']);a.set_xlabel('Adam learning rate');a.set_title(f'European | {c*100:.4f}%')
ax[0].set_ylabel('Price spread × $10^4$');ax[0].legend(fontsize=8)
fig.tight_layout();save(fig,'learning_rate')
# Band curves from archive if available; generated from existing figure rather than new analysis
# European band geometry from two independently recorded runs.
files=[next((p/'results').glob('paper_v2_legacy_28_bands*/european_NTBN*/bands.csv')),root/'european_NTBN_c0.006737946999_seed42_lr0.001/bands.csv']
fig,ax=plt.subplots(1,2,figsize=(7.5,3.05),sharey=True)
for a,f,c in zip(ax,files,[np.exp(-10),np.exp(-5)]):
    d=pd.read_csv(f);x=d.log_moneyness.to_numpy()
    a.fill_between(x,d.ntbn_lower,d.ntbn_upper,color='#197b8c',alpha=.18,label='NTBN band')
    a.plot(x,d.ntbn_lower,color='#197b8c',lw=1.5);a.plot(x,d.ntbn_upper,color='#197b8c',lw=1.5)
    a.plot(x,d.ww_lower,color='#8192a0',ls='--',lw=1.2,label='WW boundaries')
    a.plot(x,d.ww_upper,color='#8192a0',ls='--',lw=1.2)
    a.plot(x,d.delta,color='#172f43',lw=1,label='Delta')
    a.set_title(f'Fee {c*100:.4f}%');a.set_xlabel('Log-moneyness')
ax[0].set_ylabel('Hedge holding');ax[0].legend(loc='upper left',fontsize=8);fig.tight_layout();save(fig,'bands')
