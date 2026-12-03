"""Observable availability feedback, frozen return model, three regime phases."""
import json
from pathlib import Path
import numpy as np
from experiment import population,features,rollout,H,K,METRICS
def run(model,seed):
    g=np.random.default_rng(seed);n=32;blocks=24
    p=population(seed+10,'unseen',n*blocks).reshape(blocks,n,K,5)
    u=g.random((blocks,n,H,4))
    results={};cal=[]
    for mode in ['frozen','calibrated','no_teach']:
        rate=1.; rows=[]; estimates=[]
        for t in range(blocks):
            actual=.35 if 8<=t<16 else 1.
            q=p[t]; perceived=q.copy()
            if mode=='calibrated':perceived[:,:,4]=np.clip(q[:,:,4]*rate,0.,1.)
            score=np.stack([features(perceived,a)@model for a in [0,1]],-1)
            if mode=='no_teach':score[:,:,1]=-np.inf
            idx=np.argmax(score.reshape(n,-1),1);j=idx//2;a=idx%2
            chosen=q[np.arange(n),j]
            val=rollout(chosen,u[t],a,hidden=actual<1)
            base=rollout(chosen,u[t],np.zeros(n),hidden=actual<1)
            diff=val-base
            rows.append([val[:,0].mean(),val[:,1].mean(),val[:,2].mean(),100*a.mean(),diff[:,0].mean(),100*((a==1)&(diff[:,0]<0)).mean()])
            estimates.append(rate)
            # Contact availability can be observed independently of whether
            # a transaction occurs. Only past selected-partner contacts enter estimate.
            if mode=='calibrated':
                observed=(u[t,:,:,1]<actual*chosen[:,4,None]).sum()
                expected=H*chosen[:,4].sum()
                rate=np.clip(.5*rate+.5*observed/expected,.05,1.25)
        results[mode]=np.asarray(rows);cal.append(estimates)
    return results,np.asarray(cal)
def main():
    a=np.load('results/raw.npz');arr={};cs=[]
    for s,m in zip(a['seeds'],a['models']):
        r,c=run(m,int(s)+4000000);cs.append(c)
        for k,v in r.items():arr.setdefault(k,[]).append(v)
    arr={k:np.stack(v) for k,v in arr.items()}
    metrics=['own_return','partner_return','partner_options','teach_pct','teacher_dividend','teacher_loss_pct']
    out={}
    for name,x in arr.items():
        out[name]={}
        for phase,lo,hi in [('before',0,8),('disrupted',8,16),('recovered',16,24)]:
            v=x[:,lo:hi].mean(1);out[name][phase]=dict(zip(metrics,v.mean(0).tolist()))
            print(name,phase,np.round(v.mean(0),4))
    for base in ['frozen','no_teach']:
        d=(arr['calibrated']-arr[base])[:,8:16].mean(1)
        h=1.96*d.std(0,ddof=1)/np.sqrt(len(d))
        out['disrupted_contrast_'+base]={m:[float(x),float(x-y),float(x+y)] for m,x,y in zip(metrics,d.mean(0),h)}
        print('disruption contrast',base,out['disrupted_contrast_'+base])
    np.savez_compressed('results/recovery.npz',**arr,calibration=np.stack(cs),seeds=a['seeds'])
    Path('results/recovery.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
