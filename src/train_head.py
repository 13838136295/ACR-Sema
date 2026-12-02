"""Matched candidate rerankers trained only on OOF training-file predictions."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

METRICS=['Recall@5','Recall@10','NDCG@5','NDCG@10']


class Ranker(nn.Module):
    def __init__(self, dim, policy):
        super().__init__();self.policy=policy
        self.net=(nn.Sequential(nn.Linear(dim,1)) if policy=='linear' else
            nn.Sequential(nn.Linear(dim,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2 if policy=='routed' else 1)))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        if policy=='routed':
            self.register_buffer('evidence_dims',torch.tensor([0,3,6,7,8,10,11,17,18,19,24,27]))
            self.gate=nn.Sequential(nn.Linear(29,24),nn.SiLU(),nn.Linear(24,3))

    def components(self,x,base,seen):
        # Keep a separate probability for retrieval failure during training.
        # Inference compares conditional candidate likelihoods with covered
        # repeat/explore masses, without inventing a candidate for the miss class.
        v=x.index_select(-1,self.evidence_dims)
        v=torch.cat([v[:,:,:-1],-v[:,:,-1:]],-1)
        repeat=v.masked_fill(~seen[:,:,None],-9).amax(1)
        explore=v.masked_fill(seen[:,:,None],-9).amax(1)
        profile=torch.cat([x[:,0,23:26],seen[:,:5].float().mean(1,keepdim=True),
            seen[:,:10].float().mean(1,keepdim=True),repeat,explore],1)
        gate=self.gate(profile)
        z=self.net(x)+base[:,:,None]
        repeat_score=z[:,:,0].masked_fill(~seen,-1e8).log_softmax(1)
        explore_score=z[:,:,1].masked_fill(seen,-1e8).log_softmax(1)
        conditional=torch.where(seen,repeat_score,explore_score)
        score=conditional+torch.where(seen,gate[:,1,None],gate[:,2,None])
        return score,conditional,gate

    def forward(self, x, base, seen):
        if self.policy=='routed':return self.components(x,base,seen)[0]
        z=self.net(x).squeeze(-1)
        if self.policy=='local':return base+.30*z.tanh()
        return base+z


def ranks(order, target):
    m=order==target[:,None]
    return np.where(m.any(1),m.argmax(1)+1,100000)


def rank_metrics(r):
    g=1/np.log2(r+1)
    return {k:float(v.mean()) for k,v in zip(METRICS,[r<=5,r<=10,g*(r<=5),g*(r<=10)])}


def outcomes(r, original, seen):
    out={'all':rank_metrics(r),'groups':{}}
    for k,mask in [('seen',seen),('unseen',~seen),('all',np.ones(len(r),bool))]:
        a,b=original[mask],r[mask]
        if not len(a):continue
        out['groups'][k]={'n':len(a),'metrics':rank_metrics(b),
            'rescued_R5':int(((a>5)&(b<=5)).sum()),'lost_R5':int(((a<=5)&(b>5)).sum())}
    d=(r<=5).astype(float)-(original<=5).astype(float)
    rng=np.random.default_rng(322)
    boot=np.array([d[rng.integers(len(d),size=len(d))].mean() for _ in range(4000)])
    out['paired_user_R5_bootstrap95']=np.quantile(boot,[.025,.975]).tolist()
    return out


def tensors(data, width, feature):
    common=data['base'][:,:width];seen=common[:,:,2].astype(bool)
    exclusions={'nonsemantic':[7,14,15,16,17,18,19,20],
                'no_transition':[6,7,8,9,10,11,14],
                'no_personal':[3,4,5,6,7,21,22,24]}
    if feature=='common' or feature in exclusions:
        extra=np.zeros_like(data['temporal'][:,:width]);common=common.copy()
        if feature in exclusions:common[:,:,exclusions[feature]]=0
    elif feature in ('context_temporal','context_spectral'):
        extra=np.concatenate([data['contextual'][:,:width],data[feature.split('_',1)[1]][:,:width]],axis=-1)
    else:extra=data[feature][:,:width]
    x=np.concatenate([common,extra],-1).astype(np.float32,copy=False)
    return torch.from_numpy(x),torch.from_numpy(common[:,:,0].copy()),torch.from_numpy(seen)


@torch.no_grad()
def predict(model, x, base, seen, selected, ids):
    model.eval();chunks=[]
    for ix in np.array_split(selected,max(1,(len(selected)+127)//128)):
        order=model(x[ix],base[ix],seen[ix]).argsort(dim=1,descending=True,stable=True).cpu().numpy()
        chunks.append(np.take_along_axis(ids[ix],order,axis=1))
    return np.concatenate(chunks)


def boundary_loss(score, target):
    ce=F.cross_entropy(score,target)
    pos=score.gather(1,target[:,None]);mask=F.one_hot(target,score.shape[1]).bool()
    hard=score.masked_fill(mask,-1e8).topk(5,dim=1).values
    return ce+.25*F.softplus(hard-pos).mean()


def fit(data, tr, va, policy, feature, seed, out):
    start=time.perf_counter();width=10 if policy=='local' else data['candidates'].shape[1]
    x,base,seen=tensors(data,width,feature)
    ids=data['candidates'][:,:width];y=data['label'];target=ranks(ids,y)-1
    # Fit and early-stop only on the original training users' OOF logits.
    key=lambda i:hashlib.sha256(f'head-calibration:{data["users"][i]}'.encode()).digest()
    ordered=np.array(sorted(tr,key=key));n=max(1,round(.2*len(tr)))
    cal=ordered[:n];fit_ids=ordered[n:]
    if policy!='routed':fit_ids=fit_ids[target[fit_ids]<width]
    assert not (set(fit_ids)&set(cal) or set(fit_ids)&set(va) or set(cal)&set(va))
    assert len(fit_ids)>30
    mu=x[fit_ids].mean((0,1));sd=x[fit_ids].std((0,1)).clamp_min(.01)
    x=((x-mu)/sd).clamp(-8,8)
    torch.manual_seed(seed);model=Ranker(x.shape[-1],policy)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.005)
    torch_y=torch.from_numpy(target).long();rng=np.random.default_rng(seed)
    covered=target<width
    group=torch.from_numpy(np.where(covered,np.where(data['seen_target'],1,2),0)).long()
    best=(-1.,-1.);saved=None;history=[]
    for epoch in range(1,31):
        model.train()
        order=rng.permutation(fit_ids)
        for chunk in np.array_split(order,max(1,(len(order)+63)//64)):
            opt.zero_grad(set_to_none=True)
            if policy=='routed':
                scores,conditional,gate=model.components(x[chunk],base[chunk],seen[chunk])
                pos=torch.from_numpy(covered[chunk]);label=torch_y[chunk][pos]
                loss=F.cross_entropy(gate,group[chunk])
                if pos.any():
                    loss=loss-conditional[pos].gather(1,label[:,None]).mean()
                    loss=loss+.25*boundary_loss(scores[pos],label)
            else:loss=boundary_loss(model(x[chunk],base[chunk],seen[chunk]),torch_y[chunk])
            if not torch.isfinite(loss):raise FloatingPointError('head loss')
            loss.backward();opt.step()
        if epoch in [5,10,15,20,25,30]:
            p=predict(model,x,base,seen,cal,ids);score=rank_metrics(ranks(p,y[cal]))
            criterion=score['Recall@5'],score['NDCG@5'];history.append({'epoch':epoch,**score})
            if criterion>best:
                best=criterion;saved=({k:v.detach().clone() for k,v in model.state_dict().items()},epoch,score)
    model.load_state_dict(saved[0]);torch.save({'model':saved[0],'mu':mu,'sd':sd,'policy':policy,'feature':feature,
        'seed':seed,'epoch':saved[1]},out/'head.pt')
    p=predict(model,x,base,seen,va,ids);r=ranks(p,y[va]);original=ranks(data['base_top100'][va],y[va])
    np.savez(out/'predictions.npz',users=data['users'][va],target=y[va],top10=p[:,:10],ranks=r,original_ranks=original)
    return {'policy':policy,'feature':feature,'seed':seed,'fit_queries':len(fit_ids),'calibration_queries':len(cal),
        'selected_epoch':saved[1],'calibration_history':history,'candidate_width':width,
        'seconds':time.perf_counter()-start,**outcomes(r,original,data['seen_target'][va])}


def coverage(data, va):
    y=data['label'][va];seen=data['seen_target'][va]
    pools={'base_top10':data['base_top100'][va,:10],'base_top32':data['base_top100'][va,:32],
        'base_top96':data['base_top100'][va,:96],'expanded_top96':data['candidates'][va]}
    return {name:{key:{'n':int(mask.sum()),'covered':int((pool[mask]==y[mask,None]).any(1).sum())}
                for key,mask in [('all',np.ones(len(y),bool)),('seen',seen),('unseen',~seen)]} for name,pool in pools.items()}


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--seeds',default='2024');p.add_argument('--features-file',default='features_context.npz')
    p.add_argument('--modes',default='linear:common')
    cli=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cli.out.mkdir(parents=True,exist_ok=False)
    data=dict(np.load(cli.run/cli.features_file,allow_pickle=False));plan=json.loads((cli.run/'plan.json').read_text(encoding='utf8'))
    tr=np.flatnonzero(np.isin(data['users'],plan['training_ids']));va=np.flatnonzero(np.isin(data['users'],plan['validation_ids']))
    assert len(tr)==len(plan['training_ids']) and len(va)==len(plan['validation_ids'])
    ref=ranks(data['base_top100'][va],data['label'][va]);report={'dataset':plan['dataset'],'n_development':len(va),
        'original_test_accessed':False,'selection':'held-out OOF training users only',
        'candidate_coverage':coverage(data,va),'frozen_base':outcomes(ref,ref,data['seen_target'][va]),'runs':[]}
    x=data['base'][va];ids=data['candidates'][va];target=data['label'][va]
    old_score=x[:,:,3]+1.2*x[:,:,6]-.32*x[:,:,4]
    simple=np.take_along_axis(ids,np.argsort(-old_score,axis=1,kind='stable'),axis=1)
    report['count_recency_heuristic']=outcomes(ranks(simple,target),ref,data['seen_target'][va])
    print(json.dumps({'coverage':report['candidate_coverage'],'frozen_base':report['frozen_base']['all']}),flush=True)
    for seed in map(int,cli.seeds.split(',')):
        for mode in cli.modes.split(','):
            policy,feature=mode.split(':');out=cli.out/f'{policy}_{feature}_{seed}';out.mkdir()
            result=fit(data,tr,va,policy,feature,seed,out);report['runs'].append(result)
            (cli.out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
            print(json.dumps({k:v for k,v in result.items() if k!='calibration_history'}),flush=True)


if __name__=='__main__':main()
