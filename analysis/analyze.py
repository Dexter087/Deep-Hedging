"""Rebuild the audited tables and figures from the eight supplied CSVs. No GPU required."""
from pathlib import Path
import hashlib, itertools, json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest, t

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
TABLES = ROOT / "tables"
FIG = ROOT / "figures"
for directory in (TABLES, FIG):
    directory.mkdir(exist_ok=True)
OPTIONS = ["european", "lookback"]
SEEDS = [42,43,44]
BASE_SEEDS = list(range(42,47))
COSTS = [math.exp(-7.5), math.exp(-5)]
COST_GRID = [0.] + [math.exp(k/4) for k in range(-40,-19)]
MODERN = ["ZERO_HARD", "ZERO_SOFT", "WW_HARD", "WW_NTBN", "WW_SOFTPLUS"]
ALL_METHODS = ["WW", "FFN", "NTBN"] + MODERN
CLAMPS = ["WW_HARD","WW_NTBN","WW_SOFTPLUS"]
LABEL = dict(WW="WW", FFN="FFN", NTBN="NTBN", ZERO_HARD="Zero–hard", ZERO_SOFT="Zero–tanh", WW_HARD="WW–hard", WW_NTBN="WW–tanh", WW_SOFTPLUS="WW–Softplus")
COL = dict(WW="#77818e", FFN="#c28738", NTBN="#316b9e", ZERO_HARD="#6699bf", ZERO_SOFT="#c78059", WW_HARD="#344e69", WW_NTBN="#b87943", WW_SOFTPLUS="#117b6b")
METRICS = ["test_loss","premium","price_spread","mean_turnover","mean_transaction_cost","trade_frequency","trade_frequency_gt_1e-5","trade_frequency_gt_1e-3","pnl_std","cvar95_loss","mean_band_halfwidth","degenerate_band_fraction","near_zero_grad_epochs","runtime_seconds"]
KEYS = ["option","cost","method","seed","lr"]
SOURCE = {2:"European WW-tanh, LR .001",3:"Original full sweep",4:"European Softplus, LR .001",5:"Lookback Softplus, LR .001",6:"Lookback WW-hard/tanh, LR .001",7:"European WW-hard, LR .001",8:"Zero-prior hard/tanh, LR .001",9:"European three clamps, LR .01"}
EXPECTED = {2:6,3:660,4:6,5:6,6:12,7:6,8:24,9:18}
SOURCE_CONFIG = {
    2:(["european"],["WW_NTBN"],.001),
    4:(["european"],["WW_SOFTPLUS"],.001),
    5:(["lookback"],["WW_SOFTPLUS"],.001),
    6:(["lookback"],["WW_HARD","WW_NTBN"],.001),
    7:(["european"],["WW_HARD"],.001),
    8:(OPTIONS,["ZERO_HARD","ZERO_SOFT"],.001),
    9:(["european"],CLAMPS,.01)
}

def snap_cost(c):
    nearest = min(COST_GRID,key=lambda a:abs(c-a))
    if not math.isclose(float(c),nearest,rel_tol=1e-12,abs_tol=1e-15):
        raise ValueError(f"Unexpected transaction cost: {c}")
    return nearest

def read_inputs():
    frames, inventory = [], []
    for n,expected in EXPECTED.items():
        p=RAW/f"summary({n}).csv"
        x=pd.read_csv(p).rename(columns={"evaluation_repetitions":"eval_reps"})
        # Check present numeric fields before joining; later absent optional metrics remain missing.
        numeric=x.select_dtypes(include="number")
        assert np.isfinite(numeric.to_numpy()).all(), f"Nonfinite field in {p.name}"
        assert len(x)==expected, f"Unexpected count in {p.name}"
        x["cost"]=x.cost.map(snap_cost)
        assert not x.duplicated(KEYS).any()
        assert set(x.grid)=={"legacy_28"}
        assert set(x.paths)=={50000} and set(x.eval_reps)=={20}
        assert set(x.validation_interval)=={1000}
        assert np.allclose(x.price_spread,x.premium-x.zero_cost_delta_premium,rtol=0,atol=1e-14)
        assert (x.test_loss>0).all()
        assert (x.mean_turnover>=0).all() and (x.mean_transaction_cost>=0).all()
        if n==3:
            assert set(x.lr)=={.001}
            assert (x.loc[x.method=="WW","epochs"]==0).all()
            assert (x.loc[x.method!="WW","epochs"]==1000).all()
            assert np.allclose(x.utility,-x.test_loss,rtol=0,atol=1e-14)
            wanted=set(itertools.product(OPTIONS,COST_GRID,["WW","FFN","NTBN"],BASE_SEEDS,[.001]))
        else:
            o,m,lr=SOURCE_CONFIG[n]
            assert set(x.beta)=={10.} and set(x.epochs)=={1000}
            wanted=set(itertools.product(o,COSTS,m,SEEDS,[lr]))
        assert set(x[KEYS].itertuples(index=False,name=None))==wanted, f"Missing or unexpected combination in {p.name}"
        x["source_file"]=p.name
        inventory.append(dict(source_file=p.name,role=SOURCE[n],rows=len(x),runtime_seconds=x.runtime_seconds.sum(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        frames.append(x)
    data=pd.concat(frames,ignore_index=True)
    assert len(data)==738 and not data.duplicated(KEYS).any()
    # Same option/seed zero-cost reference must match across every cost, model and LR.
    assert data.groupby(["option","seed"]).zero_cost_delta_premium.agg(lambda x:x.max()-x.min()).max()<1e-14
    data.to_csv(TABLES/"all_runs.csv",index=False)
    pd.DataFrame(inventory).to_csv(TABLES/"source_inventory.csv",index=False)
    return data

def aggregate(d, group):
    cols=[k for k in METRICS if k in d]
    a=d.groupby(group,sort=True)[cols].agg(["mean","std","count"])
    a.columns=["_".join(c) for c in a.columns]
    return a.reset_index()

def pairing(d, reference, candidate, metric="price_spread"):
    pair_keys=["option","cost","seed","lr"]
    a=d[d.method==reference][pair_keys+[metric]].rename(columns={metric:"reference_value"})
    b=d[d.method==candidate][pair_keys+[metric]].rename(columns={metric:"candidate_value"})
    p=a.merge(b,on=pair_keys,validate="one_to_one")
    p["reference"]=reference;p["candidate"]=candidate;p["metric"]=metric
    # Positive benefit means smaller candidate value.
    p["benefit"]=p.reference_value-p.candidate_value
    return p

def effect(x):
    x=np.asarray(x,dtype=float)
    n=len(x); mean=x.mean();sd=x.std(ddof=1) if n>1 else np.nan
    # exact sign test, excludes numerical ties; do not pool settings as independent trials
    w=int(np.sum(x>1e-14));l=int(np.sum(x< -1e-14))
    half=float(t.ppf(.975,n-1)*sd/math.sqrt(n)) if n>1 else np.nan
    return dict(n_seeds=n,mean_benefit=mean,sd_benefit=sd,ci95_low=mean-half,ci95_high=mean+half,positive=w,negative=l,ties=n-w-l,exact_sign_p=float(binomtest(w,w+l).pvalue) if w+l else 1.)

D=read_inputs()
baseline=D[D.source_file=="summary(3).csv"].copy()
baseagg=aggregate(baseline,["option","cost","method","lr"])
baseagg.to_csv(TABLES/"baseline_five_seed_summary.csv",index=False)
matched=D[D.seed.isin(SEEDS)&D.cost.isin(COSTS)&D.lr.eq(.001)].copy()
assert len(matched)==96
assert set(matched.method)==set(ALL_METHODS)
assert matched.groupby(["option","cost","method"]).size().eq(3).all()
modern_agg=aggregate(matched,["option","cost","method","lr"])
modern_agg.to_csv(TABLES/"matched_eight_method_summary.csv",index=False)
lr_data=D[D.option.eq("european")&D.cost.isin(COSTS)&D.method.isin(CLAMPS)&D.seed.isin(SEEDS)]
assert len(lr_data)==36
lr_agg=aggregate(lr_data,["option","cost","method","lr"])
lr_agg.to_csv(TABLES/"learning_rate_summary.csv",index=False)
# Pairwise results, per setting; no pseudo-replicated significance.
pair_sets=[]
for ref in ["FFN","WW"]: pair_sets.append(pairing(baseline[baseline.cost>0],ref,"NTBN"))
for ref,cand in [("WW_NTBN","WW_SOFTPLUS"),("WW_HARD","WW_SOFTPLUS"),("ZERO_HARD","WW_HARD"),("ZERO_SOFT","WW_NTBN"),("ZERO_SOFT","ZERO_HARD"),("WW_NTBN","WW_HARD"),("NTBN","WW_SOFTPLUS")]:
    pair_sets.append(pairing(matched,ref,cand))
for ref in ["WW_HARD","WW_NTBN"]:
    pair_sets.append(pairing(lr_data[lr_data.lr.eq(.01)],ref,"WW_SOFTPLUS"))
# Test-loss paired contrasts for core questions (same sign convention).
for ref,cand in [("FFN","NTBN"),("WW","NTBN")]:
    pair_sets.append(pairing(baseline[baseline.cost>0],ref,cand,"test_loss"))
for ref in ["WW_HARD","WW_NTBN"]:
    pair_sets.append(pairing(matched,ref,"WW_SOFTPLUS","test_loss"))
    pair_sets.append(pairing(lr_data[lr_data.lr.eq(.01)],ref,"WW_SOFTPLUS","test_loss"))
pairs=pd.concat(pair_sets,ignore_index=True)
pairs.to_csv(TABLES/"paired_runs.csv",index=False)
rows=[]
for key,g in pairs.groupby(["option","cost","lr","reference","candidate","metric"]):
    q=dict(zip(["option","cost","lr","reference","candidate","metric"],key))
    q.update(effect(g.benefit))
    q["reference_mean"]=g.reference_value.mean();q["candidate_mean"]=g.candidate_value.mean()
    q["reduction_pct"]=100*q["mean_benefit"]/q["reference_mean"] if q["reference_mean"] else np.nan
    rows.append(q)
pd.DataFrame(rows).to_csv(TABLES/"paired_by_setting.csv",index=False)
# For summaries involving multiple conditions, average within seed first:
# use arithmetic mean raw difference across observed settings, explicitly equal weighted.
rows=[]
for key,g in pairs.groupby(["lr","reference","candidate","metric"]):
    unit=g.groupby("seed").benefit.mean()
    q=dict(zip(["lr","reference","candidate","metric"],key))
    q.update(effect(unit));q["n_conditions"]=g.groupby(["option","cost"]).ngroups
    q["descriptive_pair_wins"]=int((g.benefit>1e-14).sum())
    q["descriptive_pair_losses"]=int((g.benefit< -1e-14).sum())
    q["descriptive_pair_ties"]=len(g)-q["descriptive_pair_wins"]-q["descriptive_pair_losses"]
    rows.append(q)
pd.DataFrame(rows).to_csv(TABLES/"paired_seed_level_aggregate.csv",index=False)
# 2x2 prior/clamp contrast (raw spread, each seed paired through four cells).
factor=matched[matched.method.isin(MODERN[:4])].pivot(index=["option","cost","seed"],columns="method",values="price_spread").reset_index()
factor["prior_effect_hard"]=factor.WW_HARD-factor.ZERO_HARD
factor["prior_effect_tanh"]=factor.WW_NTBN-factor.ZERO_SOFT
factor["tanh_effect_zero"]=factor.ZERO_SOFT-factor.ZERO_HARD
factor["tanh_effect_ww"]=factor.WW_NTBN-factor.WW_HARD
factor["interaction"]=factor.prior_effect_tanh-factor.prior_effect_hard
factor.to_csv(TABLES/"factorial_per_seed.csv",index=False)
frows=[]
for key,g in factor.groupby(["option","cost"]):
    for name in ["prior_effect_hard","prior_effect_tanh","tanh_effect_zero","tanh_effect_ww","interaction"]:
        frows.append(dict(option=key[0],cost=key[1],contrast=name,mean=g[name].mean(),std=g[name].std(ddof=1)))
pd.DataFrame(frows).to_csv(TABLES/"factorial_contrasts.csv",index=False)
D[D.degenerate_band_fraction.notna() & D.degenerate_band_fraction.gt(0)][["option","cost","method","seed","lr","mean_band_halfwidth","degenerate_band_fraction","source_file"]].to_csv(TABLES/"degenerate_band_cases.csv",index=False)
audit=dict(total_rows=len(D),baseline_rows=len(baseline),modern_rows=len(D)-len(baseline),trained_rows=int(D.epochs.gt(0).sum()),analytic_rows=int(D.epochs.eq(0).sum()),matched_rows=len(matched),learning_rate_rows=len(lr_data),recorded_runtime_hours=float(D.runtime_seconds.sum()/3600),checks="expected grids, seed sets, methods, LR, epochs, path counts, evaluation repetitions, unique keys, finite present numeric columns, spread identity, baseline utility identity, common zero-cost reference",caveats="CSV metadata checks only. Missing optional diagnostic fields are NA; source snapshots do not prove current checkpoints or full path identity. Prior archived experiments are excluded from counts.")
(TABLES/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2))

# Plot formatting: means with sample SD, not confidence intervals.
plt.rcParams.update({"font.size":10,"axes.titlesize":12,"axes.labelsize":10,"figure.titlesize":16,"axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"legend.frameon":False,"font.family":"DejaVu Sans"})
def save(fig,name):
    fig.savefig(FIG/f"{name}.png",dpi=220,bbox_inches="tight",facecolor="white")
    fig.savefig(FIG/f"{name}.svg",bbox_inches="tight",facecolor="white")
    plt.close(fig)
def condition(ax,title):
    ax.set_title(title,loc="left",fontweight="bold")
    ax.grid(alpha=.18,axis="y")
def labelcost(c): return f"{100*c:.4f}%"
# 1 Full sweep, exclude zero from log axis (zero data retained in tables).
fig,axs=plt.subplots(1,2,figsize=(11.1,4.1),layout="constrained",sharex=True)
for o,ax in zip(OPTIONS,axs):
    for m in ["WW","FFN","NTBN"]:
        z=baseagg[(baseagg.option==o)&(baseagg.method==m)&(baseagg.cost>0)].sort_values("cost")
        x=z.cost.to_numpy()*100;y=z.price_spread_mean.to_numpy()*1e4;sd=z.price_spread_std.to_numpy()*1e4
        ax.plot(x,y,marker="o",ms=3.5,lw=1.9,label=LABEL[m],color=COL[m])
        ax.fill_between(x,y-sd,y+sd,color=COL[m],alpha=.12)
    ax.set_xscale("log");ax.set_xlabel("Proportional transaction cost (%)")
    ax.set_ylabel("Price spread (×10⁻⁴)");condition(ax,o.title())
    ax.legend(loc="upper left")
fig.suptitle("2021 reconstruction: transaction-cost sweep\nMean ± sample SD across five seeds; zero-cost point omitted from log axis",fontsize=14)
save(fig,"01_baseline_sweep")

# 2 Modern comparison, horizontal log dot/error bars, same limits (metrics >0).
fig,axs=plt.subplots(2,2,figsize=(10.8,7.8),layout="constrained",sharex=True)
order=["WW","FFN","NTBN","ZERO_HARD","ZERO_SOFT","WW_HARD","WW_NTBN","WW_SOFTPLUS"]
for (o,c),ax in zip(itertools.product(OPTIONS,COSTS),axs.flat):
    z=modern_agg[(modern_agg.option==o)&(modern_agg.cost==c)].set_index("method")
    for i,m in enumerate(order):
        row=z.loc[m];mu=row.price_spread_mean*1e4;sd=row.price_spread_std*1e4
        ax.errorbar(mu,i,xerr=sd,fmt="o",ms=6,capsize=2,color=COL[m])
    ax.set_yticks(range(len(order)),[LABEL[m] for m in order]);ax.invert_yaxis();ax.set_xscale("log")
    ax.set_xlabel("Price spread (×10⁻⁴, log scale)");condition(ax,f"{o.title()} | cost {labelcost(c)}");ax.grid(alpha=.2,axis="x")
fig.suptitle("Eight matched methods · mean ± SD across three seeds\nSame market, learning rate 0.001 and evaluation configuration",fontsize=14)
save(fig,"02_matched_methods")

# 3 2x2 ablation, log y, four controlled means per panel.
fig,axs=plt.subplots(2,2,figsize=(9.7,7.2),layout="constrained",sharey=True)
for (o,c),ax in zip(itertools.product(OPTIONS,COSTS),axs.flat):
    z=modern_agg[(modern_agg.option==o)&(modern_agg.cost==c)].set_index("method")
    for subset,label,color in [(["ZERO_HARD","ZERO_SOFT"],"No WW prior","#547b9f"),(["WW_HARD","WW_NTBN"],"WW prior","#bd7838")]:
        y=z.loc[subset,"price_spread_mean"].to_numpy()*1e4
        ax.plot([0,1],y,marker="o",lw=2.1,ms=7,label=label,color=color)
        for i,val in enumerate(y):
            # offset series in opposite directions for readable labels
            ax.annotate(f"{val:.2f}",(i,val),xytext=(7 if label=="WW prior" else -7,9 if label=="WW prior" else -9),textcoords="offset points",ha="left" if label=="WW prior" else "right",va="center",fontsize=8,color=color,bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=.5))
    ax.set_xticks([0,1],["Hard","Tanh"]);ax.set_xlim(-.25,1.25);ax.set_yscale("log");ax.set_ylim(1.9,240)
    ax.set_ylabel("Mean price spread (×10⁻⁴)");condition(ax,f"{o.title()} | cost {labelcost(c)}");ax.legend(loc="upper left",fontsize=8)
fig.suptitle("2×2 ablation: structural prior × clamp\nMeans of three paired seeds; steeper upward slopes indicate higher spread",fontsize=14)
save(fig,"03_factorial_ablation")

# 4 Gradient activity at high cost; measured methods only.
gradient= D[D.cost.eq(COSTS[1]) & D.method.isin(["WW_HARD","WW_SOFTPLUS"]) & D.near_zero_grad_epochs.notna()]
fig,ax=plt.subplots(figsize=(8.6,4.8),layout="constrained")
groups=[("european",.001),("european",.01),("lookback",.001)]
for j,m in enumerate(["WW_HARD","WW_SOFTPLUS"]):
    for i,(o,lr) in enumerate(groups):
        z=gradient[(gradient.option==o)&(gradient.lr==lr)&(gradient.method==m)].near_zero_grad_epochs
        offset=(-.19,.19)[j]
        ax.bar(i+offset,z.mean(),width=.34,color=COL[m],label=LABEL[m] if i==0 else None)
        ax.scatter(np.full(len(z),i+offset)+np.linspace(-.035,.035,len(z)),z,s=16,color="#172c32",zorder=3)
        ax.text(i+offset,z.mean()+20,f"{z.mean():.1f}",ha="center",fontsize=9)
ax.set_xticks(range(3),["European\nLR .001","European\nLR .01","Lookback\nLR .001"])
ax.set_ylim(0,1100);ax.set_ylabel("Epochs with gradient norm < 10⁻⁸ (out of 1,000)")
ax.set_title("Near-zero gradient epochs at high transaction cost",loc="left",fontweight="bold")
ax.grid(axis="y",alpha=.18);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2)
save(fig,"04_gradient_activity")

# 5 Learning rate curves; matching three seeds.
fig,axs=plt.subplots(1,2,figsize=(9.8,4.4),layout="constrained",sharey=True)
for c,ax in zip(COSTS,axs):
    for m in CLAMPS:
        z=lr_agg[(lr_agg.cost==c)&(lr_agg.method==m)].sort_values("lr")
        y=z.price_spread_mean.to_numpy()*1e4;sd=z.price_spread_std.to_numpy()*1e4
        ax.errorbar([0,1],y,yerr=sd,fmt="o-",lw=2,ms=6,capsize=3,color=COL[m],label=LABEL[m])
    ax.set_xticks([0,1],["0.001","0.01"]);ax.set_xlim(-.2,1.2)
    ax.set_yscale("log");ax.set_ylabel("Price spread (×10⁻⁴, log scale)");ax.set_xlabel("Learning rate")
    condition(ax,f"Cost {labelcost(c)}");ax.legend(fontsize=9)
fig.suptitle("European learning-rate sensitivity\nMean ± SD across three seeds",fontsize=14)
save(fig,"05_learning_rate")

# 6 Turnover vs trade frequency distinction, low cost only where turnover comparable.
fig,axs=plt.subplots(2,2,figsize=(9.6,7),layout="constrained")
for j,o in enumerate(OPTIONS):
    z=modern_agg[(modern_agg.option==o)&(modern_agg.cost==COSTS[0])].set_index("method").loc[CLAMPS]
    for i,(metric,scale,lab) in enumerate([("mean_turnover",1,"Mean turnover per path"),("trade_frequency",100,"Steps with trade > 10⁻⁸ (%)")]):
        ax=axs[i,j]
        y=z[f"{metric}_mean"].to_numpy()*scale
        ax.bar(range(3),y,color=[COL[m] for m in CLAMPS],width=.64)
        ax.set_xticks(range(3),[LABEL[m] for m in CLAMPS],rotation=0,fontsize=9);ax.set_ylabel(lab)
        ax.set_ylim(0,110 if scale==100 else max(y)*1.25)
        for n,v in enumerate(y):ax.text(n,v+(2 if scale==100 else max(y)*.035),f"{v:.2f}%" if scale==100 else f"{v:.3f}",ha="center",fontsize=9)
        condition(ax,f"{o.title()} · {lab}")
fig.suptitle("Frequent adjustments are not necessarily large trades\nLow cost (0.0553%), LR 0.001, three-seed means",fontsize=14)
save(fig,"06_turnover_frequency")
print("Wrote tables and 6 PNG/SVG figure pairs.")
