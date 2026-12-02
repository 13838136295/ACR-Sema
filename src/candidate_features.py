"""Candidate evidence from observed histories only. Scores and targets are separate."""
import argparse, json, pickle
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.fft import dct, idct


def unit(x, axis=-1):
    return x / np.maximum(np.linalg.norm(x,axis=axis,keepdims=True),1e-8)


@lru_cache(maxsize=64)
def basis_filters(length, kind):
    if kind=='spectral':
        f=np.arange(length,dtype=np.float32)/(2*length)
        lo=1/(1+np.exp((f-.0625)/.025))
        cum=1/(1+np.exp((f-.1875)/.025))
        return np.stack([lo,cum-lo,1-cum])[:,None,:]
    pos=np.arange(length); lag=pos[:,None]-pos[None,:]
    def avg(w):
        m=((lag>=0)&(lag<w)).astype(np.float32)
        return m/m.sum(1,keepdims=True)
    slow,fast=avg(16),avg(4)
    return np.stack([slow,fast-slow,np.eye(length,dtype=np.float32)-fast])


def multiscale(signal, context, kind):
    # signal[k,t] is candidate affinity to historical visit t. Context[t]
    # measures resemblance of the preceding visit t-1 to the present state.
    # The alignment evaluates context -> response, never the query target.
    n=signal.shape[1]
    if n < 2:
        return np.zeros((len(signal), 12), dtype=np.float32)
    x=signal-signal.mean(1,keepdims=True);q=context-context.mean()
    filt=basis_filters(n,kind)
    if kind=='spectral':
        bands=idct(dct(x,axis=-1,norm='ortho')[None]*filt,axis=-1,norm='ortho')
        contexts=idct(dct(q,axis=-1,norm='ortho')[None,None]*filt,axis=-1,norm='ortho')
    else:
        bands=np.einsum('bts,ks->bkt',filt,x,optimize=True)
        contexts=np.einsum('bts,s->bt',filt,q,optimize=True)[:,None]
    rms=np.sqrt(np.mean(bands**2,axis=-1));qrms=np.sqrt(np.mean(contexts**2,axis=-1))
    coupling=(bands*contexts).mean(-1)/np.maximum(rms*qrms,.002)
    result=np.stack([bands[:,:,-1],bands[:,:,-4:].mean(-1),rms,coupling],-1)
    return result.transpose(1,0,2).reshape(len(signal),-1)


def transition_matrix(sequences, size, lags):
    rows=[];cols=[];counts=[]
    for seq in sequences:
        a=np.asarray(seq,dtype=np.int32)
        for lag,weight in lags:
            if len(a)>lag:
                rows.append(a[:-lag]);cols.append(a[lag:]);counts.append(np.full(len(a)-lag,weight,np.float32))
    return coo_matrix((np.concatenate(counts),(np.concatenate(rows),np.concatenate(cols))),shape=(size,size)).tocsr()


class Evidence:
    def __init__(self, histories, sessions, coords, text, main, sub):
        self.h=histories;self.n=len(text);self.main=main;self.sub=sub
        self.geo=np.radians(coords.astype(np.float64))
        # Fixed random projection of the existing text cache; no target-dependent fit.
        rng=np.random.default_rng(825)
        self.text=unit(text @ (rng.standard_normal((text.shape[1],96),dtype=np.float32)/np.sqrt(96)))
        self.pop=np.bincount(np.concatenate(list(histories.values())),minlength=self.n).astype(np.float32)+1
        self.prior=self.pop/self.pop.sum()
        self.edges=transition_matrix(histories.values(),self.n,[(1,1.)])
        self.local=transition_matrix((v for seq in sessions.values() for v in seq),self.n,[(1,1.),(2,.35),(3,.15)])
        # Conditional coarse category statistics for candidates with no exact transition.
        self.category=transition_matrix((main[v] for v in histories.values()),int(main.max())+1,[(1,1.)])

    def similarity(self, a, b):
        return (.65*(self.text[a]@self.text[b].T)+.20*(self.main[a,None]==self.main[b])+
                .15*(self.sub[a,None]==self.sub[b])).astype(np.float32)

    def distance(self, a, b):
        x,y=self.geo[a],self.geo[b]
        delta=x[...,None,:]-y
        h=np.sin(delta[...,0]/2)**2+np.cos(x[...,None,0])*np.cos(y[...,0])*np.sin(delta[...,1]/2)**2
        return (12742*np.arcsin(np.sqrt(np.clip(h,0,1)))).astype(np.float32)

    @lru_cache(maxsize=4096)
    def neighbors(self, poi):
        ids=np.arange(self.n)
        geo=self.distance(np.array([poi]),ids)[0]
        sim=self.similarity(np.array([poi]),ids)[0]
        score=np.maximum(sim-.10,0)**2*np.exp(-geo/.75)
        score[poi]=-1
        ids=np.argsort(-score,kind='stable')[:12]
        return ids,np.maximum(score[ids],0)

    def other_transition(self, poi, seq):
        population=self.edges[poi].toarray().ravel()
        own=np.bincount(seq[1:][seq[:-1]==poi],minlength=self.n)
        return np.maximum(population-own,0).astype(np.float32)

    def conditional_evidence(self, seq, context_sim, reference_history=None):
        last=seq[-1];prior=self.prior
        reference = seq if reference_history is None else reference_history
        direct=self.other_transition(last,reference)
        ids,weights=self.neighbors(int(last));neighbor=np.zeros_like(prior);weight=0.
        for j,w in zip(ids,weights):
            row=self.other_transition(j,reference);support=float(row.sum())
            if support:
                w=float(w)*support/(support+5.)
                neighbor+=w*row/support;weight+=w
        neighbor=(neighbor+.03*prior)/(weight+.03)
        # Exact observations dominate when reliable; sparse rows shrink to peers.
        population=(direct+12*neighbor+prior)/(direct.sum()+13)
        decay=np.exp(-np.arange(len(seq)-2,-1,-1)/48)
        local_weights=(.7*(seq[:-1]==last)+.3*np.maximum(context_sim-.30,0)**2)*decay
        local=np.bincount(seq[1:],weights=local_weights,minlength=self.n)
        personal=(local+3*population)/(local.sum()+3)
        return direct,neighbor,population,local,personal

    def query(self, uid, score, width=96, pool='original', query_history=None):
        reference = self.h[uid]
        seq = reference if query_history is None else np.asarray(query_history, dtype=np.int32)
        n=len(seq);last=seq[-1];recent=seq[-64:]
        full_order=np.argsort(-score,kind='stable');rank=np.empty(self.n,np.int32);rank[full_order]=np.arange(self.n)
        count=np.bincount(seq,minlength=self.n);seen=count>0
        age=np.full(self.n,n+1,np.int32);np.minimum.at(age,seq,np.arange(n-1,-1,-1))
        context_sim=self.similarity(np.array([last]),seq[:-1])[0]
        personal_edge=np.bincount(seq[1:],weights=(seq[:-1]==last),minlength=self.n)
        personal_sem=np.bincount(seq[1:],weights=np.maximum(context_sim-.38,0)**2,minlength=self.n)
        # Backoff from exact adjacency to within-session neighborhood and geography.
        tr=self.edges[last].toarray().ravel(); neighborhood=self.local[last].toarray().ravel()
        nearby=np.zeros(self.n,np.float32)
        for i,j in enumerate(seq[-3:][::-1]):
            row=self.edges[j].toarray().ravel()
            nearby+=(.55**i)*row/max(1.,row.sum())
        geo=self.distance(np.array([last]),np.arange(self.n))[0]
        geo_prior=np.log(self.pop)-np.log1p(geo/.15)*1.8
        old=np.argsort(-(np.log1p(count)+1.2*np.log1p(personal_edge)-.32*np.log1p(age)),kind='stable')
        old=old[seen[old]][:24]
        transition=np.argsort(-(nearby+.25*neighborhood/max(1.,neighborhood.sum())),kind='stable')
        transition=transition[(nearby+.25*neighborhood)[transition]>0][:24]
        new_transition=transition[~seen[transition]][:12]
        new_geo=np.argsort(-geo_prior,kind='stable');new_geo=new_geo[~seen[new_geo]][:20]
        novel_structure=full_order[~seen[full_order]][:14]
        source_lists=[full_order[:32],old,transition,new_geo,novel_structure,new_transition]
        if pool=='context':
            direct,neighbor,population,local,personal=self.conditional_evidence(seq,context_sim,reference)
            candidate_order=np.argsort(-population,kind='stable')
            unseen_smooth=candidate_order[~seen[candidate_order]][:18]
            personal_order=np.argsort(-(np.log1p(count)+np.log1p(personal_edge)+1.5*np.log1p(local)-.32*np.log1p(age)),kind='stable')
            source_lists=[full_order[:32],personal_order[seen[personal_order]][:24],transition[:16],
                          unseen_smooth,new_geo[:12],novel_structure[:12]]
        if pool=='backbone':source_lists=[full_order[:width]]
        order=list(dict.fromkeys(int(i) for src in source_lists for i in src))[:width]
        selected=set(order)
        for i in full_order:
            if len(order)>=width:break
            if int(i) not in selected:order.append(int(i));selected.add(int(i))
        ids=np.asarray(order,dtype=np.int32)
        assert np.array_equal(ids[:10],full_order[:10]) and len(np.unique(ids))==width
        cat=self.category[self.main[last]].toarray().ravel()
        a=self.similarity(ids,recent)
        b=(ids[:,None]==recent).astype(np.float32)
        # Context alignment uses t-1; exclude the first response to avoid inventing a predecessor.
        ctxt=self.similarity(np.array([last]),recent[:-1])[0]
        ctxt=(.5*ctxt+.5*(recent[:-1]==last)).astype(np.float32)
        structure=np.clip((score[ids]-score[full_order[4]])/max(score[full_order[0]]-score[full_order[31]],.03),-6,3)
        nrep=1-len(np.unique(seq))/n
        features=np.stack([structure, np.log1p(rank[ids])/8, seen[ids], np.log1p(count[ids]),
            np.log1p(age[ids]), ids==last, np.log1p(personal_edge[ids]),np.log1p(personal_sem[ids]),
            np.log1p(tr[ids]),np.log1p(neighborhood[ids]),np.log1p(nearby[ids]*100),
            np.log1p(tr[ids]/np.maximum(self.prior[ids]*max(tr.sum(),1.),1e-4)),
            np.log(self.pop[ids]),np.log1p(geo[ids]),np.log1p(cat[self.main[ids]]),
            self.main[ids]==self.main[last],self.sub[ids]==self.sub[last],
            a[:,-1],a[:,-4:].mean(1),a.mean(1),a.max(1),b[:,-4:].mean(1),b[:,-16:].mean(1),
            np.full(width,np.log1p(n)),np.full(width,nrep),np.full(width,np.log1p(score[full_order[0]]-score[full_order[9]])),
            np.log1p(self.distance(ids,seq[-8:]).min(1)),np.log1p(self.distance(ids,seq).min(1))],axis=1).astype(np.float32)
        temporal=np.concatenate([multiscale(a[:,1:],ctxt,'temporal'),multiscale(b[:,1:],ctxt,'temporal')],1)
        spectral=np.concatenate([multiscale(a[:,1:],ctxt,'spectral'),multiscale(b[:,1:],ctxt,'spectral')],1)
        contextual=np.zeros_like(temporal)
        if pool=='context':
            # Candidate probability, personalized increment, and context support.
            # These are prior-corrected estimates, not learned target-derived features.
            cols=[np.log1p(direct[ids]),np.log1p(neighbor[ids]*1000),np.log1p(population[ids]*1000),
                  np.log1p(personal[ids]*1000),np.log(np.maximum(personal[ids],1e-9)/np.maximum(population[ids],1e-9)),
                  np.log(np.maximum(population[ids],1e-9)/self.prior[ids]),np.log1p(local[ids]),
                  np.log1p(local[ids]/np.maximum(count[ids],1)),np.full(width,np.log1p(direct.sum())),
                  np.full(width,np.log1p(local.sum()))]
            contextual[:,:len(cols)]=np.stack(cols,axis=1)
        if not all(np.isfinite(x).all() for x in [features,temporal,spectral,contextual]):raise FloatingPointError(uid)
        return ids,features,temporal,spectral,full_order[:100],contextual,source_lists


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',required=True,type=Path)
    p.add_argument('--pool',choices=['original','context','backbone'],default='original');cli=p.parse_args()
    plan=json.loads((cli.run/'plan.json').read_text(encoding='utf8'));files={k:Path(x['path']) for k,x in plan['data'].items()}
    with files['training'].open('rb') as f:sessions, labels=pickle.load(f)
    with files['coordinates'].open('rb') as f:coos=pickle.load(f)
    histories={u:np.array([p for seq in parts for p in seq],dtype=np.int32) for u,parts in sessions.items()}
    with np.load(files['semantics'],allow_pickle=False) as s:
        sem=s['text_hidden'].astype(np.float32);main=s['attr_main'].astype(np.int32);sub=s['attr_sub'].astype(np.int32)
    E=Evidence(histories,sessions,np.asarray([coos[i] for i in range(len(sem))]),sem,main,sub)
    scores=np.load(cli.run/'scores.npy',mmap_mode='r');users=plan['validation_ids'] if plan['audit_only'] else sorted(histories)
    outputs=[];sources=[];targets=[];seen_targets=[]
    for i,u in enumerate(users):
        ids,x,t,f,top,c,ss=E.query(u,scores[u],pool=cli.pool);y=labels[u]
        outputs.append((ids,x,t,f,top,c));sources.append([int(y in s) for s in ss]);targets.append(y);seen_targets.append(y in histories[u])
        if (i+1)%500==0:print(f'Features {i+1}/{len(users)}',flush=True)
    ids,x,t,f,top,c=map(np.stack,zip(*outputs))
    if cli.pool=='context':assert np.any(c!=0), 'context evidence must reach the head'
    dest='features.npz' if cli.pool=='original' else f'features_{cli.pool}.npz'
    np.savez(cli.run/dest,users=users,candidates=ids,base=x,temporal=t,spectral=f,base_top100=top,contextual=c,
             label=targets,seen_target=seen_targets,sources=sources,pool=cli.pool)
    print(f'Feature cache ready: {len(users)} × {ids.shape[1]} candidates, {x.shape[-1]} common + {t.shape[-1]} scale features',flush=True)


if __name__=='__main__':main()
