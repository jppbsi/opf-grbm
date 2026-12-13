"""v1.9 checkpointed RBM training for AIS, validation only; incremental to v1.8."""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
from run_v17 import (MODELS, fingerprint, expanded_indices, masks_for_seed,
                     audit_historical)
from run_v06 import prepare_data
from run_v03 import random_mask, reconstruction_metrics
from run_v04 import train
from run_v12_set import initial_mask
from run_v13_set import fit_policy
from rigl_rbm import fit_rigl


def nested_indices(n, original, validation, seed, sizes=(2000,10000,30000,58000)):
    """Keep original OPF 2k first; draw remaining train indices once per seed."""
    original=np.asarray(original,dtype=np.int64)
    validation=np.asarray(validation,dtype=np.int64)
    pool=expanded_indices(n,original,validation)
    if len(np.unique(original))!=len(original) or not np.isin(original,pool).all():
        raise ValueError('Invalid original training indices')
    remaining=np.setdiff1d(pool,original,assume_unique=True)
    rng=np.random.default_rng(seed+1800)
    remaining=rng.permutation(remaining)
    if not sizes or sorted(set(sizes))!=list(sizes) or sizes[0]<len(original) or sizes[-1]>len(pool):
        raise ValueError('Sizes must be increasing, >= OPF sample, <= available training pool')
    result={size:np.concatenate([original,remaining[:size-len(original)]]) for size in sizes}
    for size,idx in result.items():
        if len(idx)!=size or len(np.unique(idx))!=size or np.intersect1d(idx,validation).size:
            raise AssertionError('Invalid split')
    for a,b in zip(sizes,sizes[1:]):
        if not np.isin(result[a],result[b]).all():raise AssertionError('Non-nested samples')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['audit','train'],default='audit')
    p.add_argument('--data',default='data/mnist_with_test.npz')
    p.add_argument('--topology-root',default='results/v042')
    p.add_argument('--selection-root',default='results/v09')
    p.add_argument('--output',default='results/v19')
    p.add_argument('--sizes',type=int,nargs='+',default=[2000,58000])
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--q',type=int,default=392)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--freeze-last',type=int,default=10)
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or not a.seeds or not a.models or len(set(a.models))!=len(a.models) or a.epochs<1 or a.batch_size<1 or a.hidden!=128 or a.q!=392 or a.lr<=0 or not 0<=a.freeze_last<a.epochs:
        p.error('Invalid settings; this controlled protocol requires hidden=128 and q=392')
    x,_=prepare_data(a.data)  # test returned but never used
    audit=[]
    for seed in a.seeds:
        path=Path(a.topology_root)/f'seed_{seed}'/'k_010'/'topology.npz'
        if not path.exists():
            audit.append({'seed':seed,'status':'MISSING','topology':str(path)})
        else:
            with np.load(path) as z:
                tr=z['train_idx']; va=z['val_idx']
            if len(np.intersect1d(tr,va)) or len(np.unique(tr))!=len(tr) or len(np.unique(va))!=len(va):
                raise ValueError(f'Invalid train/validation split for seed {seed}')
            audit.append({'seed':seed,'status':'PASS','topology':str(path)})
    if any(r['status']!='PASS' for r in audit):
        raise RuntimeError('Missing historical topology; cannot run')
    out=Path(a.output)/a.mode
    if out.exists():p.error(f'Refusing to overwrite {out}; choose a new --output')
    out.mkdir(parents=True)
    (out/'configuration.json').write_text(json.dumps(vars(a),indent=2))
    results=[]
    for seed in a.seeds:
        masks,(original,validation),sources=masks_for_seed(x,seed,Path(a.topology_root),Path(a.selection_root),a.hidden,a.q)
        subsets=nested_indices(len(x),original,validation,seed,a.sizes)
        audit_info={'seed':seed,'validation_size':len(validation),'validation_hash':fingerprint(validation),
                    'opf_sample_size':len(original),'opf_sample_hash':fingerprint(original),
                    'topology_sources':sources,'test_evaluated':False,
                    'subsets':{str(size):{'size':len(idx),'hash':fingerprint(idx),'includes_opf_sample':bool(np.isin(original,idx).all()),
                                           'validation_disjoint':bool(np.intersect1d(idx,validation).size==0)} for size,idx in subsets.items()}}
        sd=out/f'seed_{seed}';sd.mkdir()
        (sd/'split_audit.json').write_text(json.dumps(audit_info,indent=2))
        if a.mode=='audit':
            print('AUDIT PASS',seed,[(k,len(v)) for k,v in subsets.items()],flush=True)
            continue
        val_x=torch.from_numpy(x[validation])
        masks.update(dense=np.ones((784,a.hidden),dtype=np.float32),
                     random=random_mask(784,a.hidden,a.q,np.random.default_rng(seed+1)))
        masks['set_c']=initial_mask(784,a.hidden,a.q,np.random.default_rng(seed+1))
        masks['rigl']=initial_mask(784,a.hidden,a.q,np.random.default_rng(seed+1))
        for size,indices in subsets.items():
            size_dir=sd/f'n_{size}';size_dir.mkdir()
            train_x=torch.from_numpy(x[indices])
            for name in a.models:
                t0=time.perf_counter()
                if name=='set_c':
                    model,hist=fit_policy(train_x,val_x,masks[name].copy(),seed,a.epochs,a.batch_size,a.lr,.05,5,a.freeze_last)
                elif name=='rigl':
                    model,hist=fit_rigl(train_x,val_x,masks[name].copy(),seed,a.epochs,a.batch_size,a.lr,.05,5,a.freeze_last)
                else:
                    model,hist=train(masks[name].copy(),train_x,val_x,a.epochs,a.batch_size,a.lr,seed)
                elapsed=time.perf_counter()-t0
                vm=reconstruction_metrics(model,val_x)
                edges=int(model.mask.sum().item())
                expected=784*a.hidden if name=='dense' else a.hidden*a.q
                if edges!=expected:raise AssertionError(f'{name}: unexpected edge count {edges}')
                row={'seed':seed,'train_examples':size,'model':name,'validation_examples':len(validation),
                     'epochs':a.epochs,'parameter_updates':a.epochs*((size+a.batch_size-1)//a.batch_size),
                     'edges':edges,'validation_bce':vm['bce'],'validation_mse':vm['mse'],
                     'training_including_epoch_validation_seconds':elapsed,'test_evaluated':False}
                results.append(row)
                torch.save({
                    'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'model': name, 'seed': seed, 'train_examples': size,
                    'validation_hash': fingerprint(validation),
                    'train_hash': fingerprint(indices),
                    'epochs': a.epochs, 'batch_size': a.batch_size, 'lr': a.lr,
                    'data_path': a.data, 'test_evaluated': False,
                }, size_dir/f'{name}_checkpoint.pt')
                with (size_dir/f'{name}_history.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
                with (out/'all_results.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
                print('DONE',row,flush=True)
    print('Output:',out)
if __name__=='__main__':main()
