"""CX-004: independently learned investments and endogenous reciprocal partnerships."""
import argparse,json,platform
from pathlib import Path
import numpy as np
N=8; A=N+2
TYPE=np.arange(N)%2
BASE=np.linspace(.9,1.5,N)
METRICS=['return','solo_options','teach_attempt_pct','teach_gain_pct','study_pct','joint_pct','isolation_pct','min_agent_return','min_agent_options','joint_edges','joint_top_share','teach_edges']
def world(seeds):
    return np.stack([np.random.default_rng(int(s)+1000000).uniform(.65,1.65,(N,N)) for s in seeds])
def simulate(seeds,episodes,steps,mode='open',complement=1.,persist=True,cost=.15,pretrained=None,removed=None,random_start=0,study_rate=.45):
    B=len(seeds); r=np.arange(B)[:,None]; ag=np.arange(N)[None,:]
    rng=[np.random.default_rng(int(s)+random_start) for s in seeds]
    coeff=world(seeds)*complement
    q=np.zeros((B,N,3,3,A)) if pretrained is None else pretrained.copy()
    active=np.ones((B,N),bool)
    if removed is not None: active[np.arange(B),removed]=False
    count=active.sum(1)
    relation=TYPE[:,None]!=TYPE[None,:]
    if mode=='fixed': relation &= (np.arange(N)[:,None]^1)==np.arange(N)[None,:]
    allowed=relation[None,:,:]&active[:,:,None]&active[:,None,:]
    hist=np.zeros((B,episodes,len(METRICS))); agents=np.zeros((B,episodes,N,6))
    teachnet=np.zeros((B,episodes,N,N),np.int16); jointnet=np.zeros_like(teachnet)
    def values(skill):
        partner=np.broadcast_to(skill[:,None,:],(B,N,N))
        v=q[r,ag,skill,0,:2]
        target=q[r[:,:,None],ag[:,:,None],skill[:,:,None],partner,np.arange(N)[None,None,:]+2]
        can=allowed&(partner<2)
        if mode=='no_teach':can[:]=False
        return np.concatenate([v,np.where(can,target,-np.inf)],axis=-1),can
    for e in range(episodes):
        s=np.zeros((B,N),int); ever=np.zeros((B,N),bool)
        reliability=np.full((B,N,N),.6)
        u=np.stack([g.random((steps,N,7+2*N)) for g in rng])
        eps=max(.03,.32*(1-e/max(1,episodes*.7))) if pretrained is None else 0.
        for t in range(steps):
            z=u[:,t]; v,can=values(s)
            greedy=np.argmax(v+1e-8*z[:,:,5:5+A],axis=2)
            kind=(3*z[:,:,0]).astype(int) if mode!='no_teach' else (2*z[:,:,0]).astype(int)
            target=np.argmax(np.where(can,z[:,:,5:5+N],-1.),axis=2)
            rand=np.where((kind==2)&can.any(2),target+2,np.minimum(kind,1))
            a=np.where((z[:,:,1]<eps)|(mode=='random'),rand,greedy)
            a=np.where(active,a,0)
            study=(a==1)&(z[:,:,2]<study_rate)
            alone=np.minimum(2,s+study)
            # Recipient accepts at most one capacity-expanding offer.
            offer=(a[:,:,None]==(np.arange(N)[None,None,:]+2))&allowed&(alone[:,None,:]<2)
            choice=np.argmax(np.where(offer,z[:,:,5:5+N],-1),axis=1)
            accepted=offer & (np.arange(N)[None,:,None]==choice[:,None,:])
            success=accepted & (z[:,None,:,3]<.9)
            gain=success.any(1); after=np.minimum(2,alone+gain)
            teachnet[:,e]+=success
            outside=BASE[None,:]+.55*after
            surplus=coeff*after[:,None,:]-.25
            valid=allowed&(after[:,:,None]>0)&(after[:,None,:]>0)&(surplus>0)
            paired=np.zeros((B,N),bool); partner=np.full((B,N),-1)
            # Simultaneous proposals; both endpoints must independently choose each other.
            for rnd in range(3):
                possible=valid&~paired[:,:,None]&~paired[:,None,:]
                score=surplus*(.2+.8*reliability)+.025*z[:,:,5+N:5+2*N]
                pick=np.argmax(np.where(possible,score,-np.inf),2)
                proposing=possible.any(2)
                mutual=proposing & proposing[r,pick] & (pick[r,pick]==ag)
                partner=np.where(mutual,pick,partner); paired|=mutual
                reliability[r,ag,pick]=np.where(proposing,.8*reliability[r,ag,pick]+.2*mutual,reliability[r,ag,pick])
            jnet=paired[:,:,None]&(partner[:,:,None]==np.arange(N)[None,None,:])
            jointnet[:,e]+=jnet
            pay=outside+np.where(paired,surplus[r,ag,np.maximum(partner,0)],0)+BASE*(a==0)-cost*(a>=2)
            pay=np.where(active,pay,0.)
            nxt=after if persist else np.zeros_like(after)
            if pretrained is None and mode!='random':
                dest=np.maximum(a-2,0); pskill=np.where(a>=2,s[r,dest],0)
                old=q[r,ag,s,pskill,a]; future=values(nxt)[0].max(2) if t+1<steps else 0.
                updated=np.where(active,old+.14*(pay+.9*future-old),old)
                q[r,ag,s,pskill,a]=updated
                if mode=='shared':
                    for k in range(2,A):
                        prior=q[r,ag,s,pskill,k]
                        q[r,ag,s,pskill,k]=np.where(active&(a>=2),updated,prior)
            s=nxt; ever|=paired
            agents[:,e]+=np.stack([pay,(1+after)*active,100*(a>=2),100*paired,100*gain,100*(a==1)],2)/steps
            assert not (paired&~active).any()
            assert (jnet.sum(1)<=1).all() and np.array_equal(jnet,jnet.transpose(0,2,1))
            assert (success.sum(1)<=1).all() and not (success&~offer).any()
            assert (after>=alone).all() and (after<=2).all() and not (jnet&~valid).any()
        aa=agents[:,e]; j=jointnet[:,e]; te=teachnet[:,e]
        def avg(v):return (v*active).sum(1)/count
        jtotal=j.sum((1,2)); jmax=j.max((1,2))
        hist[:,e]=np.stack([avg(aa[:,:,0]),avg(aa[:,:,1]),avg(aa[:,:,2]),avg(aa[:,:,4]),avg(aa[:,:,5]),avg(aa[:,:,3]),100*avg(~ever),np.where(active,aa[:,:,0],np.inf).min(1),np.where(active,aa[:,:,1],np.inf).min(1),(j>0).sum((1,2))/2,2*jmax/np.maximum(jtotal,1),(te>0).sum((1,2))],1)
    return hist,agents,teachnet,jointnet,q
def tests():
    a=simulate([1,2],5,8);b=simulate([1,2],5,8)
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    v=simulate([1,2],5,8,'no_teach')
    assert not v[2].any() and not v[0][:,:,2].any()
    v=simulate([1,2],5,8,complement=0.)
    assert not v[3].any()
    v=simulate([1,2],5,8,'fixed')
    assert not ((v[3]>0)&~((np.arange(N)[:,None]^1)==np.arange(N)[None,:])).any()
    v=simulate([1,2],5,8,pretrained=a[-1],removed=np.array([0,1]))
    assert not v[3][0,:,:,0].any() and not v[3][1,:,:,1].any()
    assert not v[2][0,:,0,:].any() and not v[2][1,:,1,:].any()
    print('PASS: replay, teaching-disabled, zero-complement, fixed-edge, removal, mutual-proposal and capacity checks')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--test',action='store_true');ap.add_argument('--seeds',type=int,default=64);ap.add_argument('--episodes',type=int,default=180);ap.add_argument('--steps',type=int,default=16);ap.add_argument('--start',type=int,default=33001);ap.add_argument('--out',default='results')
    a=ap.parse_args()
    if a.test:tests();return
    out=Path(a.out);out.mkdir(exist_ok=True); seeds=list(range(a.start,a.start+a.seeds))
    configs=[('open',1.,True,.15),('fixed',1.,True,.15),('no_teach',1.,True,.15),('random',1.,True,.15),('open',0.,True,.15),('open',1.,False,.15),('open',1.,True,.8),('open',0.,False,.15)]
    cells=[];arrays={}
    for i,c in enumerate(configs):
        v,ind,te,j,q=simulate(seeds,a.episodes,a.steps,*c)
        early=v[:,:30].mean((0,1));late=v[:,-30:].mean((0,1))
        cells.append(dict(cell=i,mode=c[0],complement=c[1],persistent=c[2],cost=c[3],early=dict(zip(METRICS,early.tolist())),late=dict(zip(METRICS,late.tolist()))))
        arrays.update({f'v{i}':v,f'i{i}':ind,f't{i}':te,f'j{i}':j,f'q{i}':q})
        print(i,c,' '.join(f'{m}={x:.3f}' for m,x in zip(METRICS,late)),flush=True)
    np.savez_compressed(out/'training.npz',seeds=seeds,metrics=METRICS,**arrays)
    (out/'training.json').write_text(json.dumps(dict(config=vars(a),python=platform.python_version(),numpy=np.__version__,cells=cells),indent=2)+'\n')
if __name__=='__main__':main()
