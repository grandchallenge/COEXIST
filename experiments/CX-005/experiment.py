"""CX-005: learned investment policies; held-out partners, persistent skill, voluntary exchange."""
import numpy as np
import json, argparse
from pathlib import Path
N=6; K=4; H=16
# Each candidate relationship has observable skill, skill retention, complement,
# price/share, and availability. Identity is stable within training worlds only.
# No reward for another agent's welfare. One unit of time can be used for teaching
# or private work. Subsequent encounters are independent voluntary transactions.
METRICS=['own_return','partner_return','partner_options','teach_pct','trade_pct','own_gain_vs_same_partner_no_teach','partner_gain_vs_same_partner_no_teach','both_gain_pct','teacher_loss_pct']
def population(seed,kind,n):
    g=np.random.default_rng(seed)
    # all factor levels appear during training; new agents have new combinations
    s=g.integers(0,2,(n,K)); retain=g.choice([.65,.95],(n,K))
    comp=g.choice([.4,1.1,1.8],(n,K)); share=g.choice([.2,.55,.8],(n,K))
    avail=g.choice([.45,.9],(n,K))
    if kind=='changed': share=1-share
    if kind=='rare': avail=np.full((n,K),.25)
    if kind=='novel': comp=g.choice([.75,1.45,2.15],(n,K));retain=g.choice([.80,.985],(n,K))
    if kind=='no_complement': comp=np.zeros((n,K))
    return np.stack([s,retain,comp,share,avail],-1)
def features(p,teach):
    s,d,c,h,v=np.moveaxis(p,-1,0)
    one=np.ones_like(s);a=one*teach
    # Generic polynomial basis; no target payoff or analytically encoded teaching dividend.
    x=np.stack([s,d,c,h,v,a],-1)
    return np.concatenate([one[...,None],x,*[(x[...,i:i+1]*x[...,i:]) for i in range(6)]],-1)
def rollout(p,u,teach,hidden=False):
    # Same exogenous shocks for teaching and control. Persistent skill evolves
    # through decay and autonomous study. Actual cooperation requires strictly
    # positive surplus for both sides; recipient can reject costly tuition.
    s,d,c,h,v=np.moveaxis(p,-1,0); skill=s.copy().astype(int)
    # Initial transfer is accepted only when useful and no recipient fee.
    transfer=(teach>0)&(skill==0)&(u[:,0,0]<.9)
    skill=np.maximum(skill,transfer)
    own=1.2*(1-teach)-.2*teach; other=np.zeros_like(own)
    opts=np.zeros_like(own);trades=np.zeros_like(own)
    for t in range(H):
        # Skill persists across interactions but can decay; recipient may self-study.
        outside=1.+.45*skill
        # Explicit outside options on both sides; cooperative work requires
        # matching surplus to exceed independent private alternatives.
        # hidden disruption changes actual availability, not perceived features.
        actual_v=v*(.35 if hidden else 1.)
        surplus=(c*skill-.35)
        own_extra=h*surplus-.10
        partner_extra=(1-h)*surplus-.10
        trade=(u[:,t,1]<actual_v)&(own_extra>0)&(partner_extra>0)
        own+=1.2+trade*own_extra
        other+=outside+trade*partner_extra
        opts+=1+skill;trades+=trade
        skill=np.where((skill==1)&(u[:,t,2]>d),0,skill)
        skill=np.maximum(skill,((skill==0)&(u[:,t,3]<.08)))
    return np.stack([own,other,opts/H,trades/H],-1)
def fit(x,y,lam=.1):
    return np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@y)
def train(seed,rounds):
    g=np.random.default_rng(seed); p=population(seed+10,'train',1)[0]
    # Four known identities, each with stable attributes except current skill.
    idx=g.integers(K,size=rounds); q=p[idx].copy(); q[:,0]=g.integers(0,2,rounds)
    a=g.integers(0,2,rounds)
    u=g.random((rounds,H,4))
    y=rollout(q,u,a)[:,0]
    # Models receive identical logged trajectories, only own return.
    x=features(q,a)
    relation=fit(x,y)
    global_mean=np.array([y[a==i].mean() for i in range(2)])
    identity=np.zeros((K,2,2))
    for j in range(K):
      for s in range(2):
       for k in range(2):
        mask=(idx==j)&(q[:,0]==s)&(a==k)
        identity[j,s,k]=y[mask].mean() if mask.any() else global_mean[k]
    return relation,identity,global_mean
def train_many(seed,rounds):
    # Multiple training populations, all identities distinct. Skill/relationship
    # regressions pool across identities; ID model receives per-slot history as a
    # deliberately identity-only nontransferable baseline.
    g=np.random.default_rng(seed)
    pops=population(seed+10,'train',64)
    pop=g.integers(len(pops),size=rounds); idx=g.integers(K,size=rounds)
    q=pops[pop,idx].copy();q[:,0]=g.integers(0,2,rounds)
    a=g.integers(0,2,rounds);u=g.random((rounds,H,4));y=rollout(q,u,a)[:,0]
    rel=fit(features(q,a),y)
    glob=np.array([[y[(q[:,0]==s)&(a==k)].mean() for k in range(2)] for s in range(2)])
    return rel,glob
def evaluate(seed,model,glob,kind,n):
    p=population(seed,kind,n);g=np.random.default_rng(seed+1000)
    # Counterfactuals are used for evaluation only, never training.
    u=g.random((n,H,4)); ii=np.arange(n); hidden=kind=='hidden'
    # same random inputs for every candidate/control; no policy sees them
    outputs=np.stack([np.stack([rollout(p[:,j],u,a*np.ones(n),hidden) for a in [0,1]],1) for j in range(K)],1)
    rel=np.stack([features(p,a)@model for a in [0,1]],-1)
    # Unknown identities: prior conditioned on recipient's skill but no relation features.
    identity=glob[p[:,:,0].astype(int)]
    perm=np.argsort(g.random((n,K)),1)
    shuffled=rel[ii[:,None],perm]
    scores={'relational':rel,'identity_prior':identity,'shuffled':shuffled,
            'no_teach':np.stack([rel[:,:,0],np.full((n,K),-np.inf)],-1),
            'random':g.random((n,K,2))}
    out={}
    for name,score in scores.items():
        # Each policy can choose either no investment or teaching with any candidate.
        # independent-only return 1.2*(H+1) is a fallback with no relationship.
        idx=np.argmax(score.reshape(n,-1),1);j=idx//2;a=idx%2
        val=outputs[ii,j,a];base=outputs[ii,j,0];diff=val-base
        arr=np.stack([val[:,0],val[:,1],val[:,2],100*a,100*val[:,3],diff[:,0],diff[:,1],100*((diff[:,0]>0)&(diff[:,2]>0)),100*((a==1)&(diff[:,0]<0))],1)
        out[name]=arr
    return out
def tests():
    p=population(1,'no_complement',32)[:,0];u=np.random.default_rng(2).random((32,H,4))
    a=rollout(p,u,np.ones(32));b=rollout(p,u,np.zeros(32))
    assert np.allclose(a[:,0]-b[:,0],-1.4) and not a[:,3].any()
    assert np.array_equal(a,rollout(p,u,np.ones(32)))
    assert (a[:,2]>=b[:,2]).all()
    p=population(3,'train',32)[:,0];p[:,0]=1
    assert np.allclose(rollout(p,u,np.ones(32))[:,0]-rollout(p,u,np.zeros(32))[:,0],-1.4)
    print('PASS: replay, no-complement negative control, skill saturation, recipient options monotonicity')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--test',action='store_true');ap.add_argument('--out',default='results');a=ap.parse_args()
    if a.test:tests();return
    out=Path(a.out);out.mkdir(exist_ok=True)
    seeds=list(range(35001,35065)); kinds=['unseen','novel','changed','rare','hidden','no_complement']; data={}; models=[]
    for s in seeds:
        model,glob=train_many(s,8192);models.append(model)
        for kind in kinds:
            d=evaluate(s+2000000,model,glob,kind,512)
            for name,arr in d.items():data.setdefault(kind+'_'+name,[]).append(arr.mean(0))
    arrays={k:np.stack(v) for k,v in data.items()};summary={}
    for k,v in arrays.items():
        summary[k]=dict(zip(METRICS,v.mean(0).tolist()))
        print(k,' '.join(f'{m}={x:.3f}' for m,x in zip(METRICS,v.mean(0))),flush=True)
    contrasts={}
    for kind in kinds:
      for base in ['identity_prior','no_teach','shuffled']:
        d=arrays[kind+'_relational']-arrays[kind+'_'+base]; h=1.96*d.std(0,ddof=1)/np.sqrt(len(d))
        contrasts[kind+'_'+base]={m:[float(x),float(x-y),float(x+y)] for m,x,y in zip(METRICS,d.mean(0),h)}
    np.savez_compressed(out/'raw.npz',seeds=seeds,models=models,**arrays)
    (out/'summary.json').write_text(json.dumps(dict(summary=summary,contrasts=contrasts),indent=2)+'\n')
if __name__=='__main__':main()
