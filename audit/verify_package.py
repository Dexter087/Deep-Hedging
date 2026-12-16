"""Validate the archived evidence and canonical CSVs, without training.
Optional --torch-load performs an actual CPU weights_only load of each .pth.
"""
import argparse
import array
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import pickletools
import sys
import zipfile

ROOT=Path(__file__).resolve().parent.parent
FOLDERS={2:'modern_compare_legacy_28_50000_1000_v1000_r20_cuda',3:'paper_v2_full_sweep',4:'softplus_full_european',5:'softplus_full_lookback',6:'clamp_comparison_lookback',7:'clamp_comparison_european_hard',8:'modern_zero_prior_controls',9:'clamp_compare_european_lr_1e-2'}
KEYS=['option','method','cost','seed','lr']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def key(r):return tuple(str(r[k]) if k in {'option','method'} else float(r[k]) for k in KEYS)
def equal(x,y):
    try:return math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-14)
    except (ValueError,TypeError):return str(x)==str(y)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--torch-load',action='store_true',help='Also load weight state dictionaries with CPU PyTorch; no training or evaluation')
    args=parser.parse_args()
    original=json.loads((ROOT/'audit/original_evidence_manifest.json').read_text(encoding='utf-8'))
    omitted=set((ROOT/'audit/omitted_redundant_sweep_pngs.txt').read_text().splitlines())
    missing=[]
    for entry in original['files']:
        n=entry['path'];p=ROOT/n
        if n in omitted:
            assert n.startswith('results/paper_v2_full_sweep/') and n.endswith('.png')
            continue
        if not p.is_file() or p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:missing.append(n)
    assert not missing, f'Original retained file integrity failures: {missing[:10]}'
    assert len(original['files'])==2567 and len(omitted)==324
    s_counts=dict(summary_rows=0,trained_histories=0,canonical_model_files=0,analytical_rows=0,gradient_histories=0,gradient_flags_verified=0)
    for source,folder in FOLDERS.items():
        path=ROOT/'results'/folder
        a=read_csv(ROOT/'analysis/data/raw'/f'summary({source}).csv')
        b=read_csv(path/'summary.csv')
        if source==2:b=[r for r in b if r['method']=='WW_NTBN']
        ai={key(r):r for r in a};bi={key(r):r for r in b}
        assert len(ai)==len(a)==len(b)==len(bi) and set(ai)==set(bi),folder
        detail={}
        for p in path.glob('*/summary.json'):
            r=json.loads(p.read_text(encoding='utf-8'));detail[key(r)]=(r,p.parent)
        for k,x in ai.items():
            y,p=detail[k]
            assert all(equal(v,bi[k][c]) and equal(v,y[c]) for c,v in x.items()), p
            s_counts['summary_rows']+=1
            if int(x['epochs'])==0:s_counts['analytical_rows']+=1;continue
            h=read_csv(p/'history.csv')
            assert [int(t['epoch']) for t in h]==list(range(1001)),p
            assert all(math.isfinite(float(t['train_loss'])) for t in h[1:]),p
            assert all(math.isfinite(float(h[i]['validation_loss'])) for i in [0,1000]),p
            assert all(not t['validation_loss'] for t in h[1:-1]),p
            assert (p/'model.pth').is_file(),p
            s_counts['trained_histories']+=1;s_counts['canonical_model_files']+=1
            if 'grad_norm' in h[0]:
                assert all(math.isfinite(float(t['grad_norm'])) and float(t['grad_norm'])>=0 for t in h[1:]),p
                s_counts['gradient_histories']+=1
                if 'near_zero_grad_epochs' in x:
                    assert sum(float(t['grad_norm'])<1e-8 for t in h[1:])==int(x['near_zero_grad_epochs']),p
                    assert all((t['grad_near_zero']=='True')==(float(t['grad_norm'])<1e-8) for t in h[1:]),p
                    s_counts['gradient_flags_verified']+=1
    assert s_counts==dict(summary_rows=738,trained_histories=518,canonical_model_files=518,analytical_rows=220,gradient_histories=78,gradient_flags_verified=48)
    # Verify hashes explicitly recorded in clamp-stage configurations.
    config_hash_entries=0
    for p in (ROOT/'results').glob('*/config.json'):
        cfg=json.loads(p.read_text(encoding='utf-8'))
        for rel,digest in cfg.get('source_sha256',{}).items():
            assert sha(ROOT/rel)==digest,(p,rel)
            config_hash_entries+=1
    # Check nested Torch serialization ZIPs without executing pickle instructions.
    state_files=0;shape_checks=0;weight_values=0
    for p in list((ROOT/'results').rglob('*.pth'))+list((ROOT/'models').rglob('*.pth')):
        with zipfile.ZipFile(p) as inner:
            assert inner.testzip() is None,p
            d=next(n for n in inner.namelist() if n.endswith('/data.pkl'))
            globals_used={arg for op,arg,_ in pickletools.genops(inner.read(d)) if op.name=='GLOBAL'}
            assert globals_used=={'collections OrderedDict','torch FloatStorage','torch._utils _rebuild_tensor_v2'},p
            storage=sorted([n for n in inner.namelist() if '/data/' in n],key=lambda n:int(n.rsplit('/',1)[1]))
            assert len(storage)==10,p
            order=next((n for n in inner.namelist() if n.endswith('/byteorder')),None)
            endian=inner.read(order).decode() if order else 'little'
            sizes=[]
            for n in storage:
                values=array.array('f');values.frombytes(inner.read(n))
                if endian!=sys.byteorder:values.byteswap()
                assert all(math.isfinite(v) for v in values),p
                sizes.append(len(values));weight_values+=len(values)
            # Model storage lengths compared to configured four-layer MLP architecture.
            j=p.parent/'summary.json'
            if p.name=='model.pth' and j.is_file():
                r=json.loads(j.read_text(encoding='utf-8'));m=r['method']
                if m in {'FFN','NTBN','WW_HARD','WW_NTBN','WW_SOFTPLUS','ZERO_HARD','ZERO_SOFT'}:
                    inputs=3 if r['option']=='european' else 4
                    outputs=1 if m=='FFN' else 2
                    if m=='FFN':inputs+=1
                    assert sizes==[inputs*32,32]+[32*32,32]*3+[32*outputs,outputs],(p,sizes)
                    shape_checks+=1
            state_files+=1
        if args.torch_load:
            import torch
            state=torch.load(p,map_location='cpu',weights_only=True)
            assert isinstance(state,dict) and len(state)==10,p
            assert all(torch.is_tensor(v) and torch.isfinite(v).all().item() for v in state.values()),p
    assert state_files==575 and shape_checks==571
    result=dict(retained_evidence_files=len(original['files'])-len(omitted),omitted_redundant_pngs=len(omitted),reported_original_commit=original.get('original_git_commit'),reported_original_clean=original.get('original_git_status')=="",all_retained_manifest_hashes_match=True,recorded_source_hash_checks=config_hash_entries,**s_counts,weight_archives=state_files,finite_float32_values=weight_values,model_storage_length_shape_checks=shape_checks,actual_torch_state_loads=state_files if args.torch_load else 0,notes='Structural, data and provenance checks only; no GPU inference or retraining. Git commit/status are from collected metadata, not a fresh remote clone.')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
