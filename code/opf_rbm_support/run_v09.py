"""v0.9: joint k/lambda validation search using ALL v0.4.2 saved topologies."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from opf_rbm import Forest, topq_mask
from run_v03 import expand_relevance, random_mask, reconstruction_metrics
from run_v04 import train
from run_v06 import relevance_scores, prepare_data
from run_v08 import mixture_scores

def save(path, rows):
    if rows:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with open(path,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def aggregate(rows):
    output=[]
    for name in sorted(set(r['model'] for r in rows)):
        rs=[r for r in rows if r['model']==name]
        item={'model':name,'n_seeds':len(rs)}
        for key in ('validation_bce','validation_mse','test_bce','test_mse'):
            v=np.asarray([r[key] for r in rs if key in r],dtype=float)
            if len(v):
                item[key+'_mean']=float(v.mean()); item[key+'_std']=float(v.std(ddof=1)) if len(v)>1 else 0.
        output.append(item)
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mnist',default='data/mnist_with_test.npz')
    p.add_argument('--previous',default='results/v042')
    p.add_argument('--output',default='results/v09')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--k-values',nargs='+',type=int,default=[10,15,20,25,30])
    p.add_argument('--lambdas',nargs='+',type=float,default=[0,.25,.4,.5,.6,.75,1])
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--q',type=int,default=392)
    p.add_argument('--search-epochs',type=int,default=30)
    p.add_argument('--final-epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--shrinkage',type=float,default=10.)
    args=p.parse_args()
    if (not args.seeds or len(set(args.seeds))!=len(args.seeds) or not args.k_values or
        len(set(args.k_values))!=len(args.k_values) or not args.lambdas or
        len(set(args.lambdas))!=len(args.lambdas) or
        any(not np.isfinite(v) or not 0<=v<=1 for v in args.lambdas) or
        args.hidden<1 or not 1<=args.q<=784 or args.search_epochs<1 or args.final_epochs<1 or
        args.batch_size<1 or args.lr<=0 or args.shrinkage<0):
        p.error('Invalid grid or training parameters')
    x,test=prepare_data(args.mnist)
    if test is None:
        p.error('Independent x_test required; run prepare_mnist_test.py')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    searches=[]; finals=[]
    for seed in args.seeds:
        previous=Path(args.previous)/f'seed_{seed}'
        directory=out/f'seed_{seed}'; directory.mkdir(exist_ok=True)
        best={}; split=None; seed_search=[]
        for k in args.k_values:
            path=previous/f'k_{k:03d}'/'topology.npz'
            if not path.exists(): raise FileNotFoundError(f'Missing topology {path}')
            with np.load(path) as z:
                tr,va=z['train_idx'].copy(),z['val_idx'].copy()
                forest=Forest(z['predecessor'].copy(),z['root'].copy())
                roots=z['roots'].copy(); chosen=z['selected_region_indices'].copy()
                alloc={a:z[f'allocation_{a}'].copy() for a in ('uniform','complexity')}
                orig={a:z[f'mask_opf_{a}'].copy() for a in ('uniform','complexity')}
            if split is None: split=(tr,va)
            elif not(np.array_equal(tr,split[0]) and np.array_equal(va,split[1])):
                raise ValueError('Inconsistent train/validation indices across k')
            if any(len(alloc[a])!=len(chosen) or int(alloc[a].sum())!=args.hidden for a in alloc):
                raise ValueError('Hidden count differs from saved topology')
            scores=relevance_scores(x[tr],forest,roots,shrinkage=args.shrinkage)
            train_x,val_x=torch.from_numpy(x[tr]),torch.from_numpy(x[va])
            for lam in args.lambdas:
                relevance=mixture_scores(scores['original'],scores['variance'],lam)
                for a in ('uniform','complexity'):
                    mask=topq_mask(expand_relevance(relevance[:,chosen],alloc[a]),args.q)
                    if lam==0 and not np.array_equal(mask,orig[a]):
                        raise ValueError('Original mask mismatch: check --q and topology')
                    _,history=train(mask,train_x,val_x,args.search_epochs,args.batch_size,args.lr,seed)
                    row={'seed':seed,'model':'opf_'+a,'k':k,'lambda':lam,'edges':int(mask.sum()),
                         'search_bce':history[-1]['bce'],'search_mse':history[-1]['mse']}
                    seed_search.append(row); name=row['model']
                    if name not in best or (row['search_bce'],k,lam)<(best[name]['search_bce'],best[name]['k'],best[name]['lambda']):
                        best[name]=row
                    print('SEARCH',row,flush=True)
        save(directory/'search_results.csv',seed_search); searches.extend(seed_search)
        (directory/'selection.json').write_text(json.dumps(best,indent=2))
        tr,va=split; train_x,val_x=torch.from_numpy(x[tr]),torch.from_numpy(x[va])
        masks={'dense':np.ones((784,args.hidden),dtype=np.float32),
               'random':random_mask(784,args.hidden,args.q,np.random.default_rng(seed+1))}
        for a in ('uniform','complexity'):
            winner=best['opf_'+a]
            with np.load(previous/f'k_{winner["k"]:03d}'/'topology.npz') as z:
                forest=Forest(z['predecessor'].copy(),z['root'].copy())
                roots=z['roots'].copy(); chosen=z['selected_region_indices'].copy()
                allocation=z[f'allocation_{a}'].copy()
            scores=relevance_scores(x[tr],forest,roots,shrinkage=args.shrinkage)
            rel=mixture_scores(scores['original'],scores['variance'],winner['lambda'])
            masks['opf_'+a]=topq_mask(expand_relevance(rel[:,chosen],allocation),args.q)
        seed_final=[]
        for name,mask in masks.items():
            model,hist=train(mask,train_x,val_x,args.final_epochs,args.batch_size,args.lr,seed)
            metrics=reconstruction_metrics(model,torch.from_numpy(test))
            row={'seed':seed,'model':name,'selected_k':best[name]['k'] if name in best else '',
                 'selected_lambda':best[name]['lambda'] if name in best else '',
                 'edges':int(mask.sum()),'validation_bce':hist[-1]['bce'],
                 'validation_mse':hist[-1]['mse'],'test_bce':metrics['bce'],'test_mse':metrics['mse']}
            seed_final.append(row); print('FINAL',row,flush=True)
            torch.save(model.state_dict(),directory/f'{name}_final_state.pt')
        save(directory/'final_results.csv',seed_final); finals.extend(seed_final)
        save(out/'all_search_results.csv',searches)
        save(out/'all_final_results.csv',finals)
        save(out/'aggregate_summary.csv',aggregate(finals))
    paired=[]
    for name in ('opf_uniform','opf_complexity'):
        for metric in ('test_bce','test_mse'):
            diffs=[]
            for seed in args.seeds:
                by={r['model']:r for r in finals if r['seed']==seed}
                if name in by and 'random' in by: diffs.append(by[name][metric]-by['random'][metric])
            if diffs:
                d=np.asarray(diffs)
                paired.append({'model':name,'metric':metric,'n_seeds':len(d),'mean_difference':float(d.mean()),
                               'std_difference':float(d.std(ddof=1)) if len(d)>1 else 0.,'better_seeds':int((d<0).sum())})
    save(out/'paired_vs_random.csv',paired)
    print('SUMMARY',aggregate(finals))
    print('Test was not used for k/lambda selection. Reconstruction metrics are not log-likelihood.')

if __name__=='__main__': main()
