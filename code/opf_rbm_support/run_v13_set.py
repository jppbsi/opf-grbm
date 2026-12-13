"""v1.3: validation-only selection of SET-inspired rewiring policies, then one test evaluation.

Preserves v1.2 unchanged. Each seed's three policies are selected by validation BCE.
This is exploratory given prior examination of v1.2 test results.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from opf_rbm import MaskedBernoulliRBM
from run_v03 import reconstruction_metrics
from run_v06 import prepare_data
from run_v12_set import initial_mask, rewire, write_csv

POLICIES = {'A': (0.05, 1), 'B': (0.10, 5), 'C': (0.05, 5)}

def fit_policy(train_x, val_x, mask, seed, epochs, batch_size, lr, fraction, every, freeze_last):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1701)
    model = MaskedBernoulliRBM(mask)
    history=[]
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(train_x)).split(batch_size):
            model.cd1_step(train_x[idx], learning_rate=lr)
        changed=0
        if epoch % every == 0 and epoch <= epochs-freeze_last and epoch < epochs:
            changed=rewire(model,fraction,rng)
        m=reconstruction_metrics(model,val_x)
        history.append({'epoch':epoch,'validation_bce':m['bce'],'validation_mse':m['mse'],
                        'rewired_edges':changed,'edges':int(model.mask.sum().item())})
    return model,history

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['fashion_mnist','emnist_balanced','mnist'],required=True)
    p.add_argument('--data')
    p.add_argument('--topology-root',default='results/v11')
    p.add_argument('--output-root',default='results/v13_set')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--q',type=int,default=392)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=0.01)
    p.add_argument('--freeze-last',type=int,default=10)
    p.add_argument('--skip-test',action='store_true',help='Run policy selection without evaluating test set')
    a=p.parse_args()
    if not (a.seeds and len(a.seeds)==len(set(a.seeds)) and a.hidden>0 and 0<a.q<784 and a.epochs>0 and a.batch_size>0 and a.lr>0 and 0<=a.freeze_last<a.epochs):
        p.error('Invalid parameters')
    path=Path(a.data or ('data/mnist_with_test.npz' if a.dataset=='mnist' else f'data/{a.dataset}_with_test.npz'))
    x,test=prepare_data(path)
    if test is None and not a.skip_test: p.error('Test split required')
    out=Path(a.output_root)/a.dataset
    if out.exists(): p.error(f'Output directory exists: {out}; refusing overwrite')
    out.mkdir(parents=True)
    all_candidates=[]; all_selected=[]
    for seed in a.seeds:
        root=Path('results/v042') if a.dataset=='mnist' else Path(a.topology_root)/a.dataset/'topologies'
        topology=root/f'seed_{seed}'/'k_010'/'topology.npz'
        if not topology.exists(): p.error(f'Missing topology: {topology}')
        with np.load(topology) as z:
            tr=z['train_idx'].copy(); va=z['val_idx'].copy()
        if len(np.intersect1d(tr,va)): raise ValueError('Train/validation overlap')
        train_x=torch.from_numpy(x[tr]); val_x=torch.from_numpy(x[va])
        mask=initial_mask(x.shape[1],a.hidden,a.q,np.random.default_rng(seed+1))
        candidates=[]
        sd=out/f'seed_{seed}'; sd.mkdir()
        for name,(fraction,every) in POLICIES.items():
            t0=time.perf_counter()
            model,hist=fit_policy(train_x,val_x,mask,seed,a.epochs,a.batch_size,a.lr,fraction,every,a.freeze_last)
            row={'seed':seed,'policy':name,'rewire_fraction':fraction,'rewire_every':every,
                 'freeze_last':a.freeze_last,'validation_bce':hist[-1]['validation_bce'],
                 'validation_mse':hist[-1]['validation_mse'],
                 'edges':int(model.mask.sum().item()),'training_seconds':time.perf_counter()-t0}
            candidates.append((row,model)); all_candidates.append(row)
            write_csv(sd/f'policy_{name}_history.csv',hist)
            print('VALIDATION',row,flush=True)
        best_row,best_model=min(candidates,key=lambda item:(item[0]['validation_bce'],item[0]['policy']))
        selected=dict(best_row)
        if not a.skip_test:
            metrics=reconstruction_metrics(best_model,torch.from_numpy(test))
            selected.update(test_bce=metrics['bce'],test_mse=metrics['mse'])
        all_selected.append(selected)
        (sd/'selection.json').write_text(json.dumps(selected,indent=2))
        write_csv(out/'all_validation_candidates.csv',all_candidates)
        write_csv(out/'all_selected_results.csv',all_selected)
        print('SELECTED',selected,flush=True)
    (out/'configuration.json').write_text(json.dumps(vars(a)|{'policies':POLICIES},indent=2))

if __name__=='__main__': main()
