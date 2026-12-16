"""Section 5 reconstruction of Imaki et al., arXiv:2103.01775.
Independent implementation of the paper architecture, not the authors' full code.
Version 2: explicit time-grid choices; separate output directories; optional methods.
Legacy grid is a public-repository-compatible hypothesis, not a confirmed paper setting.
Run from the project root; no extra dependencies beyond the existing environment.
"""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SIGMA, DT, STEPS = 0.2, 1 / 365, 30
STRIKE = {'european': 1.0, 'lookback': 1.03}
COSTS = [0.] + [math.exp(k / 4) for k in range(-40, -19)]
LOW, HIGH = math.exp(-7.5), math.exp(-5)


def cdf(x):
    return 0.5 * torch.erfc(-x / math.sqrt(2))


def pdf(x):
    return torch.exp(-x.square() / 2) / math.sqrt(2 * math.pi)


def greeks(x, option):
    """Zero-rate continuous-monitoring BS reference; hold running max fixed.
    Lookback derivatives obtained analytically from the PFHedge price formula.
    The actual payoff below is monitored at discrete daily dates, as in paper.
    """
    s, t, vol = x[..., 0], x[..., 1], x[..., 2]
    v = vol * t.sqrt()
    spot = STRIKE[option] * s.exp()
    if option == 'european':
        d = s / v + v / 2
        return cdf(d), pdf(d) / (spot * v)
    a = s - x[..., 3].clamp_min(0)
    d = a / v + v / 2
    delta = (2 + v * d) * cdf(d) + v * pdf(d)
    gamma = (cdf(d) + 2 * pdf(d) / v) / spot
    return delta, gamma


def clamp_band(prev, lower, upper):
    # Paper section 4.1: use midpoint when bounds cross.
    return torch.where(lower > upper, (lower + upper) / 2,
                       torch.maximum(lower, torch.minimum(prev, upper)))


def mlp(inputs, outputs):
    layers = []
    for i in range(4):
        layers.extend([nn.Linear(inputs if i == 0 else 32, 32), nn.ReLU()])
    return nn.Sequential(*layers, nn.Linear(32, outputs))


class Hedge(nn.Module):
    def __init__(self, option, method):
        super().__init__()
        self.method = method
        n = 3 if option == 'european' else 4
        self.net = mlp(n if method == 'NTBN' else n + 1,
                       2 if method == 'NTBN' else 1)

    def bounds(self, x, delta):
        w = F.leaky_relu(self.net(x), negative_slope=0.01)
        return delta - w[..., 0], delta + w[..., 1]

    def forward(self, x, prev, delta):
        if self.method == 'NTBN':
            lo, hi = self.bounds(x, delta)
            return clamp_band(prev, lo, hi)
        return delta + torch.tanh(self.net(torch.cat((x, prev[:, None]), -1)).squeeze(-1))


def market(option, paths, device, generator, grid='paper_30'):
    n = 30 if grid == 'paper_30' else 28
    # Match the controlled audit, including its shared 30-row random stream.
    z = torch.randn(30, paths, device=device, generator=generator)
    t = torch.arange(n + 1, device=device, dtype=z.dtype) * DT
    drift_t = torch.linspace(0, 30 * DT, n + 1, device=device, dtype=z.dtype) if grid == 'legacy_28' else t
    brownian = torch.cat([torch.zeros_like(z[:1]), z[:n].cumsum(0)]) * SIGMA * math.sqrt(DT)
    logs = brownian - 0.5 * SIGMA ** 2 * drift_t[:, None]
    prices = logs.exp()
    s = logs[:-1] - math.log(STRIKE[option])
    expiry = (30 if grid == 'legacy_28' else n) * DT - t[:-1]
    features = [s, expiry[:, None].expand_as(s), torch.full_like(s, SIGMA)]
    if option == 'lookback':
        features.append(s.cummax(0).values)
    x = torch.stack(features, -1)
    delta, gamma = greeks(x, option)
    payoff = (prices[-1] if option == 'european' else prices.amax(0)) - STRIKE[option]
    return prices, x, delta, gamma, payoff.clamp_min(0)


def pnl(data, cost, model=None, method='WW', stats=False):
    prices, x, delta, gamma, payoff = data
    prev = torch.zeros_like(payoff)
    result = -payoff
    if stats:
        turnover = torch.zeros_like(payoff)
        fees = torch.zeros_like(payoff)
    if method == 'WW':
        halfwidth = (1.5 * cost * prices[:-1] * gamma.square()).pow(1 / 3)
    # All strategies include initial trade costs, no separate terminal liquidation.
    # This matches the P&L convention in the repository notebook.
    for i in range(prices.shape[0] - 1):
        if method == 'WW':
            hedge = clamp_band(prev, delta[i] - halfwidth[i], delta[i] + halfwidth[i])
        elif method == 'NAKED':
            hedge = prev
        else:
            hedge = model(x[i], prev, delta[i])
        trade = (hedge - prev).abs()
        fee = cost * prices[i] * trade
        result = result + hedge * (prices[i + 1] - prices[i]) - fee
        if stats:
            turnover += trade
            fees += fee
        prev = hedge
    if stats:
        return result, turnover, fees
    return result


def make_generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


@torch.no_grad()
def evaluate(option, cost, model, method, args, device, seed, stats=False):
    generator = make_generator(device, seed)
    losses, premiums = [], []
    turnovers, fees, no_trades = [], [], []
    for _ in range(args.eval_reps):
        data = market(option, args.paths, device, generator, args.grid)
        if stats:
            result, turnover, fee = pnl(data, cost, model, method, stats=True)
            turnovers.append(turnover.mean().item())
            fees.append(fee.mean().item())
            no_trades.append((turnover < 1e-8).float().mean().item())
        else:
            result = pnl(data, cost, model, method)
        loss = (-result).exp().mean().item()
        losses.append(loss)
        premiums.append(math.log(loss))
    average = lambda values: sum(values) / len(values)
    result = (average(losses), average(premiums))
    if stats:
        return (*result, average(turnovers), average(fees), average(no_trades))
    return result


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def atomic_save(obj, path):
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def write_csv(rows, path):
    temp = path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)


def run_one(option, cost, method, seed, lr, args, device, output):
    tag = f'{option}_{method}_c{cost:.10g}_seed{seed}_lr{lr:.6g}'
    folder = output / tag
    folder.mkdir(exist_ok=True)
    summary = folder / 'summary.json'
    if summary.exists():
        print('Already completed:', tag, flush=True)
        return
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    started = time.perf_counter()
    history, elapsed = [], 0.
    model = None
    checkpoint = folder / 'checkpoint.pth'
    if method not in ('WW', 'NAKED'):
        model = Hedge(option, method).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        first = 1
        if checkpoint.exists():
            ck = torch.load(checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            history, first, elapsed = ck['history'], ck['epoch'] + 1, ck['elapsed']
            print('Resuming', tag, 'from epoch', first, flush=True)
        else:
            val, _ = evaluate(option, cost, model, method, args, device, seed + 1000000)
            history.append({'epoch': 0, 'train_loss': None, 'validation_loss': val})
        progress = tqdm(range(first, args.epochs + 1), desc=tag, dynamic_ncols=True)
        for epoch in progress:
            # Explicit per-epoch seeds ensure exact stream restart and paired comparisons.
            generator = make_generator(device, seed * 100000 + epoch)
            data = market(option, args.paths, device, generator, args.grid)
            opt.zero_grad(set_to_none=True)
            loss = (-pnl(data, cost, model, method)).exp().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss: {tag}, epoch {epoch}')
            loss.backward()
            opt.step()
            value = loss.item()
            row = {'epoch': epoch, 'train_loss': value, 'validation_loss': None}
            if epoch % args.val_every == 0 or epoch == args.epochs:
                row['validation_loss'], _ = evaluate(option, cost, model, method, args, device, seed + 1000000 + epoch)
            history.append(row)
            progress.set_postfix(loss=f'{value:.6f}')
            if epoch % args.save_every == 0 or epoch == args.epochs:
                sync(device)
                atomic_save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                             'epoch': epoch, 'history': history,
                             'elapsed': elapsed + time.perf_counter() - started}, checkpoint)
                write_csv(history, folder / 'history.csv')
        atomic_save(model.state_dict(), folder / 'model.pth')
    # Final test stream independent of both training and validation; paired across methods.
    loss, premium, turnover, fees, no_trades = evaluate(option, cost, model, method, args, device, seed + 2000000, stats=True)
    # Shared zero-cost Black-Scholes delta reference, as in Section 5.1.
    zero_loss, zero_premium = evaluate(option, 0., None, 'WW', args, device, seed + 2000000)
    sync(device)
    result = {'option': option, 'method': method, 'cost': cost, 'seed': seed, 'lr': lr,
              'epochs': args.epochs if model is not None else 0, 'paths': args.paths,
              'evaluation_repetitions': args.eval_reps, 'validation_interval': args.val_every,
              'grid': args.grid, 'test_loss': loss, 'utility': -loss, 'premium': premium,
              'mean_turnover': turnover, 'mean_transaction_cost': fees, 'no_trade_fraction': no_trades,
              'zero_cost_delta_premium': zero_premium, 'price_spread': premium - zero_premium,
              'runtime_seconds': elapsed + time.perf_counter() - started,
              'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2 if device.type == 'cuda' else None}
    if option == 'european' and method == 'NTBN':
        with torch.no_grad():
            s = torch.linspace(-0.1, 0.1, 201, device=device)
            x = torch.stack([s, torch.full_like(s, 15/365), torch.full_like(s, SIGMA)], -1)
            d, g = greeks(x, option)
            lo, hi = model.bounds(x, d)
            mid = (lo + hi) / 2
            lo, hi = torch.where(lo > hi, mid, lo), torch.where(lo > hi, mid, hi)
            w = (1.5 * cost * s.exp() * g.square()).pow(1/3)
            vals = torch.stack([s, d, lo, hi, d-w, d+w], -1).cpu().numpy()
            pd.DataFrame(vals, columns=['log_moneyness','delta','ntbn_lower','ntbn_upper','ww_lower','ww_upper']).to_csv(folder/'bands.csv', index=False)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(vals[:,0], vals[:,1], '--', label='BS delta')
            ax.plot(vals[:,0], vals[:,2], color='black', label='NTBN')
            ax.plot(vals[:,0], vals[:,3], color='black')
            ax.plot(vals[:,0], vals[:,4], color='tab:orange', label='WW')
            ax.plot(vals[:,0], vals[:,5], color='tab:orange')
            ax.set(xlabel='Log moneyness', ylabel='Hedge ratio', title=f'European bands: c={cost:.5g}')
            ax.legend(); fig.tight_layout(); fig.savefig(folder/'bands.png', dpi=180); plt.close(fig)
    tmp = summary.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    tmp.replace(summary)
    print(json.dumps(result, indent=2), flush=True)


def aggregate(output, plots=True):
    rows = [json.loads(p.read_text()) for p in output.glob('*/summary.json')]
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(['option','cost','seed','lr','method'])
    df.to_csv(output/'summary.csv', index=False)
    metrics = ['utility', 'premium', 'price_spread']
    df.groupby(['option','cost','method','lr'])[metrics].agg(['mean','std','count']).to_csv(output/'aggregate.csv')
    if not plots:
        return
    for (option, cost, seed, lr), group in df.groupby(['option','cost','seed','lr']):
        fig, ax = plt.subplots(figsize=(8,5))
        for row in group.itertuples():
            if row.method in ('WW', 'NAKED'):
                ax.axhline(row.test_loss, color='tab:orange' if row.method == 'WW' else 'tab:gray', linestyle='--', label=f'{row.method} (test)')
            else:
                path = output / f'{option}_{row.method}_c{cost:.10g}_seed{seed}_lr{lr:.6g}' / 'history.csv'
                h = pd.read_csv(path).dropna(subset=['validation_loss'])
                ax.plot(h.epoch, h.validation_loss, label=row.method)
        ax.set(xlabel='Training iterations',ylabel='Negative expected utility',title=f'{option}: c={cost:.5g}, seed={seed}, lr={lr:g}')
        ax.legend(); fig.tight_layout(); fig.savefig(output/f'learning_{option}_c{cost:.10g}_seed{seed}_lr{lr:.6g}.png',dpi=180); plt.close(fig)
    for (option, lr), group in df.groupby(['option','lr']):
        group = group[group.cost > 0]
        if group.empty:
            continue
        for metric in ['utility','price_spread']:
            fig, ax = plt.subplots(figsize=(8,5))
            for method, data in group.groupby('method'):
                m = data.groupby('cost')[metric].agg(['mean','std']).reset_index()
                ax.errorbar(m.cost,m['mean'],yerr=m['std'].fillna(0),marker='o',label=method)
            ax.set_xscale('log')
            if metric == 'price_spread' and (group[metric] > 0).all():
                ax.set_yscale('log')
            ax.set(xlabel='Transaction cost',ylabel=metric.replace('_',' '),title=f'{option}: {metric.replace("_"," ")} (lr={lr:g})')
            ax.legend(); fig.tight_layout(); fig.savefig(output/f'{option}_{metric}_lr{lr:.6g}.png',dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['smoke','convergence','sweep','appendix','bands'], default='convergence')
    p.add_argument('--grid', choices=['paper_30','consistent_28','legacy_28'], default='legacy_28')
    p.add_argument('--methods', nargs='+', choices=['WW','NTBN','FFN','NAKED'])
    p.add_argument('--paths', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--eval-reps', type=int)
    p.add_argument('--val-every', type=int, default=10)
    p.add_argument('--save-every', type=int, default=50)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--options', nargs='+', choices=list(STRIKE))
    p.add_argument('--costs', type=float, nargs='+')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    smoke = args.stage == 'smoke'
    args.paths = args.paths if args.paths is not None else (1000 if smoke else 50000)
    args.epochs = args.epochs if args.epochs is not None else (2 if smoke else 1000)
    args.eval_reps = args.eval_reps if args.eval_reps is not None else (2 if smoke else 20)
    if min(args.paths,args.epochs,args.eval_reps,args.val_every,args.save_every) <= 0:
        p.error('All numeric counts must be positive.')
    seeds = args.seeds or ([42,43,44,45,46] if args.stage == 'sweep' else [42])
    options = args.options or (['european'] if args.stage in ('appendix','bands') else list(STRIKE))
    costs = args.costs or (COSTS if args.stage == 'sweep' else [math.exp(-10),HIGH] if args.stage == 'bands' else [LOW] if smoke else [LOW,HIGH])
    if any(not 0 <= c < 1 for c in costs) or any(s < 0 or s >= 9_000_000 for s in seeds):
        p.error('Costs must be in [0,1); seeds must be nonnegative and below 9000000.')
    lrs = [0.0001,0.01] if args.stage == 'appendix' else [0.001]
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Verify the active environment.')
    output = args.output or ROOT/'results'/f'paper_v2_{args.grid}_{args.stage}_{args.paths}_{args.epochs}_v{args.val_every}_r{args.eval_reps}_{args.device}'
    output.mkdir(parents=True, exist_ok=True)
    config = {'paths':args.paths,'epochs':args.epochs,'eval_reps':args.eval_reps,'val_every':args.val_every,'device':args.device,'torch':str(torch.__version__),'cuda':torch.version.cuda,'implementation':'paper_v2','grid':args.grid}
    cfg = output/'config.json'
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError('Output directory configuration differs; choose a new --output.')
    cfg.write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('Output:', output, '\nDevice:',device,'\nConfiguration:',config,flush=True)
    if device.type == 'cpu':
        torch.set_num_threads(2)
    for option,cost,seed,lr in itertools.product(options,costs,seeds,lrs):
        for method in (args.methods or ['WW','NTBN','FFN','NAKED']):
            run_one(option,cost,method,seed,lr,args,device,output)
            aggregate(output, plots=False)
    aggregate(output)
    print('Completed. Summary:',output/'summary.csv',flush=True)


if __name__ == '__main__':
    main()
