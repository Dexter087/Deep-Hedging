"""A3 clamp ablation: copy of modern/modern_comparison.py with one added model, WW_SOFTPLUS.
Original: modern/modern_comparison.py (unchanged). Original docstring follows.

Controlled architecture comparison of Imaki (2021/2023) and Arzel & Lehdili (2026).
Place in Deep-Hedging/modern/; imports existing reproduction/paper_reproduction_v2.py.
Uses the original project's 28-step legacy grid and loss, not the 2026 paper's
one-year setup. See arXiv:2603.29994v1, equations 58, 60–62.

Changes relative to modern_comparison.py (everything else is identical):
  1. METHODS and --methods accept WW_SOFTPLUS: WW prior + zero-initialised residual
     (same as WW_HARD / WW_NTBN) + normalized Softplus clamp
     (experiments/clamp_ablation/clamp_functions.py). Same beta as the tanh clamp.
  2. Band has an explicit clamp mode: hard (ZERO_HARD, WW_HARD), tanh (ZERO_SOFT,
     WW_NTBN), softplus (WW_SOFTPLUS). Band.bounds and the hard/tanh branches are
     unchanged; regression tests check equality with the original Band.
  3. Extra test metrics, added as new columns only (existing ones unchanged):
     trade_frequency / no_trade_fraction at thresholds 1e-5 and 1e-3, mean band
     half-width, fraction of degenerate/crossed band evaluations (h <= 1e-7).
     They are computed only during evaluation, never during training.
  4. history.csv gains grad_near_zero (gradient norm < 1e-8); summary gains
     near_zero_grad_epochs. Non-finite loss/gradient still stops the run as before.
  5. Config version clamp_v1 (plus SHA-256 of the two original scripts); default
     output directory results/clamp_<stage>_...; never reuse an old directory.

Smoke:  python modern/modern_clamp_ablation.py --stage smoke --device cpu --methods WW_HARD WW_NTBN WW_SOFTPLUS
Pilot:  see notebooks / README for the exact command.
"""
import argparse, hashlib, itertools, json, math, sys, time
from pathlib import Path
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
ROOT=Path(__file__).resolve().parent.parent
# Also permits testing beside the original script before installation.
sys.path.insert(0, str(ROOT/'reproduction'))
sys.path.insert(0, str(ROOT/'experiments'/'clamp_ablation'))
import paper_reproduction_v2 as base
from clamp_functions import softplus_clamp

METHODS=['FFN','NTBN','WW_NTBN','ZERO_HARD','ZERO_SOFT','WW_HARD','WW_SOFTPLUS']
PRIOR_METHODS=('WW_HARD','WW_NTBN','WW_SOFTPLUS')
CLAMP_MODE={'ZERO_HARD':'hard','WW_HARD':'hard','ZERO_SOFT':'tanh','WW_NTBN':'tanh','WW_SOFTPLUS':'softplus'}
TRADE_THRESHOLDS=(1e-8,1e-5,1e-3)   # 1e-8 is the original convention
NEAR_ZERO_GRAD=1e-8

class Band(nn.Module):
    def __init__(self, option, method, beta=10.):
        super().__init__()
        self.prior=method in PRIOR_METHODS
        self.mode=CLAMP_MODE[method]
        self.soft=self.mode!='hard'          # kept for backward compatibility
        self.beta=beta
        self.net=base.mlp(3 if option=='european' else 4,2)
        # All Band variants use zero residual initialization. The historical
        # NTBN baseline separately retains the original random initialization.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def bounds(self,x,delta,gamma,spot,cost):
        residual=self.net(x)
        prior=(1.5*cost*spot*gamma.square()).pow(1/3) if self.prior else torch.zeros_like(delta)
        w=F.leaky_relu(prior[...,None]+residual,negative_slope=.01)
        return delta-w[...,0],delta+w[...,1]
    def forward(self,x,prev,delta,gamma,spot,cost):
        lo,hi=self.bounds(x,delta,gamma,spot,cost)
        if self.mode=='hard':
            return base.clamp_band(prev,lo,hi)
        if self.mode=='softplus':
            # Normalized Softplus clamp; same h <= 1e-7 midpoint fallback as below.
            return softplus_clamp(prev,lo,hi,self.beta)
        # Eq. 62. LeakyReLU does not guarantee positive widths; extend the
        # original code's midpoint convention to crossed or degenerate bands.
        m=(lo+hi)/2; h=(hi-lo)/2
        safe=h.clamp_min(1e-7)
        return torch.where(h>1e-7,m+h*torch.tanh(self.beta*(prev-m)/safe),m)

def make_model(option,method,beta):
    return base.Hedge(option,method) if method in ('NTBN','FFN') else Band(option,method,beta)

def pnl(data,cost,model,method,stats=False):
    prices,x,delta,gamma,payoff=data
    prev=torch.zeros_like(payoff); result=-payoff
    if stats:
        turnover=torch.zeros_like(payoff); fees=torch.zeros_like(payoff)
        trades={t:torch.zeros_like(payoff) for t in TRADE_THRESHOLDS}
        halfwidth=torch.zeros_like(payoff); degenerate=torch.zeros_like(payoff)
    for i in range(prices.shape[0]-1):
        if method in ('NTBN','FFN'):
            hedge=model(x[i],prev,delta[i])
        else:
            hedge=model(x[i],prev,delta[i],gamma[i],prices[i],cost)
        trade=(hedge-prev).abs(); fee=cost*prices[i]*trade
        result=result+hedge*(prices[i+1]-prices[i])-fee
        if stats:
            turnover+=trade; fees+=fee
            for t in TRADE_THRESHOLDS: trades[t]+=(trade>t).float()
            if method not in ('NTBN','FFN'):
                # Diagnostic only (evaluation is under no_grad); recomputes the same bounds.
                lo,hi=model.bounds(x[i],delta[i],gamma[i],prices[i],cost)
                h=(hi-lo)/2; halfwidth+=h; degenerate+=(h<=1e-7).float()
        prev=hedge
    if stats:
        n=prices.shape[0]-1
        extra=dict(trades={t:v/n for t,v in trades.items()},halfwidth=halfwidth/n,degenerate=degenerate/n)
        return result,turnover,fees,extra['trades'][1e-8],extra
    return result

@torch.no_grad()
def evaluate(option,cost,model,method,a,device,seed):
    g=base.make_generator(device,seed)
    rows=[]
    for _ in range(a.eval_reps):
        data=base.market(option,a.paths,device,g,a.grid)
        p,t,f,tf,ex=pnl(data,cost,model,method,True)
        loss=(-p).exp().mean().item()
        q=torch.quantile(p,.05)
        row=dict(test_loss=loss,premium=math.log(loss),mean_turnover=t.mean().item(),mean_transaction_cost=f.mean().item(),no_trade_fraction=(t<1e-8).float().mean().item(),trade_frequency=tf.mean().item(),pnl_std=p.std(unbiased=False).item(),cvar95_loss=-p[p<=q].mean().item())
        # Added metrics (new columns; the original ones above are unchanged).
        for thr,name in ((1e-5,'1e-5'),(1e-3,'1e-3')):
            row[f'trade_frequency_gt_{name}']=ex['trades'][thr].mean().item()
            row[f'no_trade_fraction_lt_{name}']=(t<thr).float().mean().item()
        row['mean_band_halfwidth']=ex['halfwidth'].mean().item() if method not in ('NTBN','FFN') else float('nan')
        row['degenerate_band_fraction']=ex['degenerate'].mean().item() if method not in ('NTBN','FFN') else float('nan')
        rows.append(row)
    return {k:sum(r[k] for r in rows)/len(rows) for k in rows[0]}

def run(option,cost,method,seed,a,device,out):
    folder=out/f'{option}_{method}_c{cost:.10g}_seed{seed}'; folder.mkdir(exist_ok=True)
    done=folder/'summary.json'
    if done.exists(): return
    torch.manual_seed(seed)
    model=make_model(option,method,a.beta).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    ck=folder/'checkpoint.pth'; start=1; hist=[]; elapsed=0.
    if ck.exists():
        state=torch.load(ck,map_location=device,weights_only=True)
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); start=state['epoch']+1; hist=state['history']; elapsed=state['elapsed']
        print('Resuming',folder.name,'from epoch',start,flush=True)
    base.sync(device); t0=time.perf_counter()
    if not hist:
        hist.append(dict(epoch=0,train_loss=None,validation_loss=evaluate(option,cost,model,method,a,device,seed+1000000)['test_loss'],grad_norm=None,grad_near_zero=None))
    bar=tqdm(range(start,a.epochs+1),desc=folder.name)
    for epoch in bar:
        data=base.market(option,a.paths,device,base.make_generator(device,seed*100000+epoch),a.grid)
        opt.zero_grad(set_to_none=True)
        loss=(-pnl(data,cost,model,method)).exp().mean()
        if not torch.isfinite(loss): raise FloatingPointError(f'Non-finite loss at {folder.name}, {epoch}')
        loss.backward()
        grad=torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None])).item()
        if not math.isfinite(grad): raise FloatingPointError(f'Non-finite gradient at {folder.name}, {epoch}')
        opt.step(); v=None
        if epoch%a.val_every==0 or epoch==a.epochs:
            v=evaluate(option,cost,model,method,a,device,seed+1000000+epoch)['test_loss']
        hist.append(dict(epoch=epoch,train_loss=loss.item(),validation_loss=v,grad_norm=grad,grad_near_zero=bool(grad<NEAR_ZERO_GRAD)))
        bar.set_postfix(loss=f'{loss.item():.6f}')
        if epoch%50==0 or epoch==a.epochs:
            base.sync(device)
            base.atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,history=hist,elapsed=elapsed+time.perf_counter()-t0),ck)
            base.write_csv(hist,folder/'history.csv')
    base.atomic_save(model.state_dict(),folder/'model.pth')
    metrics=evaluate(option,cost,model,method,a,device,seed+2000000)
    _,zero=base.evaluate(option,0.,None,'WW',a,device,seed+2000000)
    base.sync(device)
    near_zero=sum(1 for h in hist if h.get('grad_near_zero'))
    row=dict(option=option,method=method,cost=cost,seed=seed,lr=a.lr,beta=a.beta,grid=a.grid,paths=a.paths,epochs=a.epochs,eval_reps=a.eval_reps,validation_interval=a.val_every,zero_cost_delta_premium=zero,price_spread=metrics['premium']-zero,runtime_seconds=elapsed+time.perf_counter()-t0,near_zero_grad_epochs=near_zero,**metrics)
    tmp=done.with_suffix('.tmp'); tmp.write_text(json.dumps(row,indent=2)); tmp.replace(done)
    print(json.dumps(row,indent=2),flush=True)

def aggregate(out):
    rows=[json.loads(p.read_text()) for p in out.glob('*/summary.json')]
    if not rows:return
    df=pd.DataFrame(rows).sort_values(['option','cost','seed','method']); df.to_csv(out/'summary.csv',index=False)
    metrics=['test_loss','premium','price_spread','mean_turnover','mean_transaction_cost','no_trade_fraction','trade_frequency','pnl_std','cvar95_loss','runtime_seconds',
             'trade_frequency_gt_1e-5','trade_frequency_gt_1e-3','no_trade_fraction_lt_1e-5','no_trade_fraction_lt_1e-3','mean_band_halfwidth','degenerate_band_fraction','near_zero_grad_epochs']
    metrics=[m for m in metrics if m in df.columns]
    df.groupby(['option','cost','method'])[metrics].agg(['mean','std','count']).to_csv(out/'aggregate.csv')

def source_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('reproduction/paper_reproduction_v2.py','modern/modern_comparison.py','experiments/clamp_ablation/clamp_functions.py')}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['smoke','compare','ablation'],default='smoke'); p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--paths',type=int);p.add_argument('--epochs',type=int);p.add_argument('--eval-reps',type=int);p.add_argument('--val-every',type=int)
    p.add_argument('--seeds',type=int,nargs='+');p.add_argument('--costs',type=float,nargs='+');p.add_argument('--options',nargs='+',choices=['european','lookback']);p.add_argument('--methods',nargs='+',choices=METHODS)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--beta',type=float,default=10.);p.add_argument('--grid',choices=['legacy_28','consistent_28','paper_30'],default='legacy_28');p.add_argument('--output',type=Path)
    a=p.parse_args(); smoke=a.stage=='smoke'
    a.paths=a.paths if a.paths is not None else (128 if smoke else 50000);a.epochs=a.epochs if a.epochs is not None else (2 if smoke else 1000);a.eval_reps=a.eval_reps if a.eval_reps is not None else (1 if smoke else 20);a.val_every=a.val_every if a.val_every is not None else (1 if smoke else 100)
    if min(a.paths,a.epochs,a.eval_reps,a.val_every)<=0 or a.lr<=0 or a.beta<=0:p.error('positive counts, lr and beta required')
    seeds=a.seeds or ([42] if smoke else [42,43,44]); costs=a.costs if a.costs is not None else ([base.LOW] if smoke else [base.LOW,base.HIGH]); options=a.options or (['european','lookback'] if smoke else ['european'])
    methods=a.methods or (METHODS if smoke else ['FFN','NTBN','WW_NTBN'] if a.stage=='compare' else ['ZERO_HARD','ZERO_SOFT','WW_HARD','WW_NTBN'])
    if any(not 0<=c<1 for c in costs):p.error('cost out of range')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: switch to a GPU runtime or use --device cpu with a separate output folder')
    if a.device=='cpu':torch.set_num_threads(2)
    device=torch.device(a.device)
    out=a.output or ROOT/'results'/f'clamp_{a.stage}_{a.grid}_{a.paths}_{a.epochs}_v{a.val_every}_r{a.eval_reps}_b{a.beta:g}_{a.device}';out.mkdir(parents=True,exist_ok=True)
    config=dict(paths=a.paths,epochs=a.epochs,eval_reps=a.eval_reps,val_every=a.val_every,device=a.device,grid=a.grid,lr=a.lr,beta=a.beta,version='clamp_v1',torch=str(torch.__version__),source_sha256=source_hashes())
    cfg=out/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:raise ValueError('Output configuration mismatch; choose another output directory')
    cfg.write_text(json.dumps(config,indent=2))
    print('Output:',out,'\nConfiguration:',json.dumps(config),flush=True)
    for option,cost,seed,method in itertools.product(options,costs,seeds,methods):
        run(option,cost,method,seed,a,device,out); aggregate(out)
    print('Completed:',out/'summary.csv')
if __name__=='__main__':main()
