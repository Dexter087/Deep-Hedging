"""Audit paper_reproduction.py without retraining or changing existing results.
Put this file next to paper_reproduction.py and run from the project root.
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd
import torch
import paper_reproduction as p

ROOT = Path(__file__).resolve().parent.parent
PAPER_ZERO = {'european': 0.022101, 'lookback': 0.018053}  # Table B2/B4, WW column


def data_for(z, option, grid):
    """Use common normal increments across the grid variants."""
    n = 30 if grid == 'paper_30' else 28
    t = torch.arange(n + 1, device=z.device, dtype=z.dtype) * p.DT
    drift_t = torch.linspace(0, 30*p.DT, n+1, device=z.device, dtype=z.dtype) if grid == 'legacy_28' else t
    brownian = torch.cat([torch.zeros_like(z[:1]), z[:n].cumsum(0)]) * p.SIGMA * math.sqrt(p.DT)
    logs = brownian - 0.5*p.SIGMA**2 * drift_t[:, None]
    prices = logs.exp()
    s = logs[:-1] - math.log(p.STRIKE[option])
    # Legacy notebook computes time-to-expiry from nominal maturity, not its last price observation.
    expiry = (30 if grid == 'legacy_28' else n)*p.DT - t[:-1]
    x = [s, expiry[:,None].expand_as(s), torch.full_like(s,p.SIGMA)]
    if option == 'lookback':
        x.append(s.cummax(0).values)
    x = torch.stack(x,-1)
    d,g = p.greeks(x,option)
    payoff = ((prices[-1] if option == 'european' else prices.amax(0)) - p.STRIKE[option]).clamp_min(0)
    return prices,x,d,g,payoff


@torch.no_grad()
def evaluate(data, cost, model=None, method='WW'):
    prices,x,d,g,payoff = data
    prev = torch.zeros_like(payoff)
    result = -payoff.clone()
    turnover = torch.zeros_like(payoff)
    fees = torch.zeros_like(payoff)
    if method == 'WW':
        w = (1.5 * cost * prices[:-1] * g.square()).pow(1/3)
    for i in range(len(prices)-1):
        hedge = (p.clamp_band(prev,d[i]-w[i],d[i]+w[i]) if method == 'WW' else
                 model(x[i],prev,d[i]) if method != 'NAKED' else prev)
        trade = (hedge-prev).abs()
        fee = cost*prices[i]*trade
        result += hedge*(prices[i+1]-prices[i])-fee
        turnover += trade
        fees += fee
        prev = hedge
    return {'premium': (-result).exp().mean().log().item(),
            'mean_payoff': payoff.mean().item(),
            'mean_terminal_spot': prices[-1].mean().item(),
            'mean_turnover': turnover.mean().item(),
            'mean_transaction_cost': fees.mean().item(),
            'no_trade_fraction': (turnover < 1e-8).float().mean().item()}


def check_greeks():
    # Differentiate continuous-monitoring price with running maximum held fixed.
    # Equivalent two branches of the public PFHedge pricing formula.
    spot = torch.tensor([.94, 1., 1.02, 1.04, 1.08],dtype=torch.float64,requires_grad=True)
    mx = torch.tensor([1.,1.,1.03,1.08,1.10],dtype=torch.float64)
    strike = 1.03
    t = torch.tensor([3.,15.,30.,10.,20.],dtype=torch.float64)/365
    v = p.SIGMA*t.sqrt()
    a = (spot/torch.maximum(mx,torch.full_like(mx,strike))).log()
    d1 = a/v+v/2
    d2 = d1-v
    base = spot*(p.cdf(d1)+v*(d1*p.cdf(d1)+p.pdf(d1)))
    price = torch.where(mx<strike,base-strike*p.cdf(d2),base-strike+mx*(1-p.cdf(d2)))
    delta = torch.autograd.grad(price.sum(),spot,create_graph=True)[0]
    gamma = torch.autograd.grad(delta.sum(),spot)[0]
    x = torch.stack([(spot/strike).log(),t,torch.full_like(t,p.SIGMA),(mx/strike).log()],-1)
    d,g = p.greeks(x,'lookback')
    err_d=(d-delta).abs().max().item(); err_g=(g-gamma).abs().max().item()
    print(f'Lookback Greek max absolute errors vs price differentiation: delta={err_d:.3e}, gamma={err_g:.3e}')
    assert err_d<1e-9 and err_g<1e-8


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a.add_argument('--paths',type=int,default=50000)
    a.add_argument('--reps',type=int,default=20)
    a.add_argument('--seed',type=int,default=2000042)
    a.add_argument('--run-dir',type=Path,default=ROOT/'results'/'paper_convergence_50000_1000_v10_r20_cuda')
    a.add_argument('--output',type=Path,default=ROOT/'results'/'financial_audit')
    args=a.parse_args()
    if min(args.paths,args.reps)<1: a.error('paths and reps must be positive')
    device=torch.device(args.device)
    if device.type=='cpu': torch.set_num_threads(2)
    print('Nominal maturity/dt:',repr((30/365)/(1/365)))
    sys.path.insert(0,str(ROOT/'original'))
    try:
        from utils import generate_geometric_brownian_motion
        sample=generate_geometric_brownian_motion(3,device=device)
        print('Actual original generator shape:',tuple(sample.shape),'price increments:',sample.shape[0]-1)
    except ImportError:
        print('Original utils.py not available; direct shape check skipped.')
    check_greeks()
    models={}
    for option in p.STRIKE:
        for cost in (p.LOW,p.HIGH):
            for method in ('NTBN','FFN'):
                file=args.run_dir/f'{option}_{method}_c{cost:.10g}_seed42_lr0.001'/'model.pth'
                if file.is_file():
                    model=p.Hedge(option,method).to(device)
                    model.load_state_dict(torch.load(file,map_location=device,weights_only=True))
                    models[option,cost,method]=model.eval()
    rows=[]
    gen=p.make_generator(device,args.seed)
    for rep in range(args.reps):
        z=torch.randn(30,args.paths,device=device,generator=gen)
        for option in p.STRIKE:
            for grid in ('paper_30','consistent_28','legacy_28'):
                data=data_for(z,option,grid)
                # No retraining: analytical benchmarks only on alternative grids.
                configs=[(0.,'WW'),(p.LOW,'WW'),(p.HIGH,'WW'),(p.HIGH,'NAKED')]
                if grid=='paper_30': configs += [(c,m) for o,c,m in models if o==option]
                for cost,method in configs:
                    row=evaluate(data,cost,models.get((option,cost,method)),method)
                    rows.append(dict(rep=rep+1,option=option,grid=grid,cost=cost,method=method,**row))
        print(f'Evaluation {rep+1}/{args.reps}',flush=True)
    df=pd.DataFrame(rows)
    summary=df.groupby(['option','grid','cost','method'],as_index=False).mean(numeric_only=True).drop(columns='rep')
    std=df.groupby(['option','grid','cost','method']).premium.std().rename('premium_std').reset_index()
    summary=summary.merge(std,on=['option','grid','cost','method'])
    zero=summary[(summary.cost==0)&(summary.method=='WW')].copy()
    zero['paper_zero_premium']=zero.option.map(PAPER_ZERO)
    zero['relative_error_pct']=100*(zero.premium-zero.paper_zero_premium)/zero.paper_zero_premium
    args.output.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.output/'replications.csv',index=False)
    summary.to_csv(args.output/'audit_summary.csv',index=False)
    zero.to_csv(args.output/'zero_cost_comparison.csv',index=False)
    print('\nZERO-COST COMPARISON\n',zero[['option','grid','premium','paper_zero_premium','relative_error_pct']].to_string(index=False))
    print('\nHIGH COST LOOKBACK\n',summary[(summary.option=='lookback')&(summary.cost==p.HIGH)][['grid','method','premium','mean_turnover','no_trade_fraction']].to_string(index=False))
    print('Saved to:',args.output)

if __name__=='__main__': main()
