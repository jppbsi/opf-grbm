"""v1.7: audit original 2k protocol and run expanded, validation-only RBM study.

OPF topology is NEVER refit; original 2k sample remains a subset of expanded
training. Test data is NEVER evaluated. Prior exploratory hyperparameters are frozen.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from opf_rbm import Forest, topq_mask
from run_v03 import expand_relevance, random_mask, reconstruction_metrics
from run_v04 import train
from run_v06 import prepare_data, relevance_scores
from run_v08 import mixture_scores
from run_v12_set import initial_mask
from run_v13_set import fit_policy
from rigl_rbm import fit_rigl

MODELS=('dense','random','opf_uniform','opf_complexity','set_c','rigl')
def fingerprint(a):
    return hashlib.sha256(np.asarray(a,dtype=np.int64).tobytes()).hexdigest()
def split_audit(tr,va,n):
    tr=np.asarray(tr,dtype=np.int64); va=np.asarray(va,dtype=np.int64)
    if not len(tr) or not len(va) or len(np.unique(tr))!=len(tr) or len(np.unique(va))!=len(va):
        raise ValueError('Empty or duplicated split')
    if tr.min()<0 or va.min()<0 or tr.max()>=n or va.max()>=n or np.intersect1d(tr,va).size:
        raise ValueError('Overlapping or invalid indices')
    return tr,va

def expanded_indices(n, original_train, validation):
    """All original training-pool samples except original validation, no test use."""
    candidate=np.setdiff1d(np.arange(n,dtype=np.int64),validation,assume_unique=True)
    if not np.isin(original_train,candidate).all():
        raise ValueError('Original OPF sample not subset of expanded training')
    return candidate

def masks_for_seed(x,seed,topology_root,selection_root,hidden,q):
    selections=json.loads((selection_root/f'seed_{seed}'/'selection.json').read_text())
    if not {'opf_uniform','opf_complexity'} <= set(selections):
        raise ValueError('Missing v0.9 OPF selections')
    masks={}; split=None; topology_files=[]
    for allocator in ('uniform','complexity'):
        w=selections['opf_'+allocator]; k=int(w['k']); lam=float(w['lambda'])
        path=topology_root/f'seed_{seed}'/f'k_{k:03d}'/'topology.npz'
        with np.load(path) as z:
            tr,va=split_audit(z['train_idx'],z['val_idx'],len(x))
            forest=Forest(z['predecessor'].copy(),z['root'].copy())
            roots=z['roots'].copy(); chosen=z['selected_region_indices'].copy()
            alloc=z[f'allocation_{allocator}'].copy()
        if split is None: split=(tr,va)
        elif not (np.array_equal(tr,split[0]) and np.array_equal(va,split[1])):
            raise ValueError('OPF topologies use different splits')
        if int(alloc.sum())!=hidden: raise ValueError('Hidden budget differs from saved topology')
        t0=time.perf_counter()
        scores=relevance_scores(x[tr],forest,roots,shrinkage=10.0)
        relevance=mixture_scores(scores['original'],scores['variance'],lam)
        mask=topq_mask(expand_relevance(relevance[:,chosen],alloc),q)
        if mask.shape!=(784,hidden) or int(mask.sum())!=hidden*q:
            raise ValueError('OPF mask budget mismatch')
        masks['opf_'+allocator]=mask
        topology_files.append({'model':'opf_'+allocator,'path':str(path),'k':k,'lambda':lam,
                               'relevance_and_mask_seconds':time.perf_counter()-t0})
    return masks,split,topology_files

def audit_historical(root,n):
    rows=[]
    for seed in (42,43,44,45,46):
        path=root/f'seed_{seed}'/'k_010'/'topology.npz'
        if not path.exists():
            rows.append({'seed':seed,'status':'MISSING','topology':str(path)})
            continue
        with np.load(path) as z: tr,va=split_audit(z['train_idx'],z['val_idx'],n)
        rows.append({'seed':seed,'status':'PASS','original_train':len(tr),
                     'original_validation':len(va),'expanded_train':n-len(va),
                     'train_hash':fingerprint(tr),'validation_hash':fingerprint(va)})
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/mnist_with_test.npz')
    p.add_argument('--topology-root',default='results/v042')
    p.add_argument('--selection-root',default='results/v09')
    p.add_argument('--output',default='results/v17')
    p.add_argument('--mode',choices=['audit','expanded'],default='audit')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--q',type=int,default=392)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--freeze-last',type=int,default=10)
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or not a.seeds or a.epochs<1 or a.batch_size<1 or a.hidden<1 or not 0<a.q<784 or a.lr<=0 or not 0<=a.freeze_last<a.epochs:
        p.error('Invalid arguments')
    x,_=prepare_data(a.data) # x_test loaded by loader but never accessed/evaluated
    out=Path(a.output)/a.mode
    if out.exists():p.error(f'Refusing to overwrite {out}')
    out.mkdir(parents=True)
    topo_root=Path(a.topology_root)
    audit=audit_historical(topo_root,len(x))
    (out/'historical_split_audit.json').write_text(json.dumps(audit,indent=2))
    if any(r['status']!='PASS' for r in audit):
        raise FileNotFoundError('Missing historical topologies; see historical_split_audit.json')
    if a.mode=='audit':
        print(json.dumps(audit,indent=2)); print('No training or test evaluation performed.');return
    results=[]
    for seed in a.seeds:
        sd=out/f'seed_{seed}';sd.mkdir()
        masks,(original_train,validation),topo=masks_for_seed(x,seed,topo_root,Path(a.selection_root),a.hidden,a.q)
        expanded=expanded_indices(len(x),original_train,validation)
        audit_row={'seed':seed,'train_pool':len(x),'opf_sample':len(original_train),
                   'validation':len(validation),'expanded_train':len(expanded),
                   'original_train_subset':bool(np.isin(original_train,expanded).all()),
                   'validation_disjoint':bool(not np.intersect1d(expanded,validation).size),
                   'expanded_train_hash':fingerprint(expanded),'validation_hash':fingerprint(validation),
                   'opf_topology_sources':topo,'test_used':False,
                   'caution':'Previously selected k/lambda used validation and test was consulted in prior versions; exploratory replication.'}
        (sd/'split_and_topology_audit.json').write_text(json.dumps(audit_row,indent=2))
        train_x=torch.from_numpy(x[expanded]);val_x=torch.from_numpy(x[validation])
        masks.update(dense=np.ones((784,a.hidden),dtype=np.float32),
                     random=random_mask(784,a.hidden,a.q,np.random.default_rng(seed+1)))
        masks['set_c']=initial_mask(784,a.hidden,a.q,np.random.default_rng(seed+1))
        masks['rigl']=initial_mask(784,a.hidden,a.q,np.random.default_rng(seed+1))
        for name in a.models:
            t0=time.perf_counter()
            if name=='set_c':model,hist=fit_policy(train_x,val_x,masks[name],seed,a.epochs,a.batch_size,a.lr,.05,5,a.freeze_last)
            elif name=='rigl':model,hist=fit_rigl(train_x,val_x,masks[name],seed,a.epochs,a.batch_size,a.lr,.05,5,a.freeze_last)
            else:model,hist=train(masks[name],train_x,val_x,a.epochs,a.batch_size,a.lr,seed)
            elapsed=time.perf_counter()-t0
            vm=reconstruction_metrics(model,val_x)
            edges=int(model.mask.sum().item())
            expected=784*a.hidden if name=='dense' else a.hidden*a.q
            if edges!=expected:raise AssertionError(f'{name}: wrong edge budget')
            row={'seed':seed,'model':name,'train_examples':len(expanded),'opf_sample_examples':len(original_train),
                 'validation_examples':len(validation),'epochs':a.epochs,
                 'parameter_updates':a.epochs*((len(expanded)+a.batch_size-1)//a.batch_size),
                 'edges':edges,'validation_bce':vm['bce'],'validation_mse':vm['mse'],
                 'training_including_epoch_validation_seconds':elapsed,
                 'test_evaluated':False}
            results.append(row)
            with (sd/f'{name}_history.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
            with (out/'all_results.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
            print('DONE',row,flush=True)
    (out/'configuration.json').write_text(json.dumps(vars(a),indent=2))
    print('Output:',out)
if __name__=='__main__':main()
