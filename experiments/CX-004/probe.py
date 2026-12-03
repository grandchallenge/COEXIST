import json
from pathlib import Path
import numpy as np
from experiment import simulate,METRICS,N
a=np.load('results/training.npz');seeds=a['seeds'].tolist()
def contrast(x,y):
    d=x-y;h=1.96*d.std(0,ddof=1)/np.sqrt(len(d))
    return {m:{'delta':float(v),'lo':float(v-w),'hi':float(v+w)} for m,v,w in zip(METRICS,d.mean(0),h)}
summary={}; arrays={}
for j,k in [(0,1),(0,2),(0,3),(0,4)]:
    x=a[f'v{j}'][:,-30:].mean(1); y=a[f'v{k}'][:,-30:].mean(1)
    d=a[f'i{j}'][:,-30:].mean(1)-a[f'i{k}'][:,-30:].mean(1)
    joint=((d[:,:,0]>0)&(d[:,:,1]>0)).all(1)
    summary[f'train_{j}_{k}']=dict(metrics=contrast(x,y),all_agents_strict_both=int(joint.sum()),agent_mean_delta=d.mean(0).tolist())
    print('train',j,k,'return',summary[f'train_{j}_{k}']['metrics']['return'],'all strict',joint.sum(),flush=True)
# Nodes selected by distinct partners across last 30 episodes, ties broken by joint volume and index.
j=a['j0'][:,-30:]
central=np.argmax((j>0).sum((1,3))*1000+j.sum((1,3)),axis=1)
random=np.array([np.random.default_rng(s+900000).integers(N) for s in seeds])
for cell,mode in [(0,'open'),(1,'fixed'),(2,'no_teach')]:
    for label,removed in [('intact',None),('targeted',central),('random',random)]:
        v,i,t,j,q=simulate(seeds,48,16,mode,pretrained=a[f'q{cell}'],removed=removed,random_start=800000)
        key=f'{mode}_{label}';arrays.update({key+'_v':v,key+'_i':i,key+'_t':t,key+'_j':j})
        # Compare same survivors; remove omitted agent from intact counterfactual.
        summary[key]=dict(zip(METRICS,v.mean((0,1)).tolist()))
        if removed is not None:
            mask=np.arange(N)[None,:]!=removed[:,None]
            iv=arrays[f'{mode}_intact_i'].mean(1); tv=i.mean(1)
            d=((tv-iv)*mask[:,:,None]).sum(1)/(N-1)
            h=1.96*d.std(0,ddof=1)/np.sqrt(len(d))
            summary[key]['survivor_delta']={'mean':d.mean(0).tolist(),'halfwidth':h.tolist()}
        print(key,{m:round(summary[key][m],3) for m in ['return','solo_options','teach_attempt_pct','joint_pct','isolation_pct','joint_edges']},'survivor delta',summary[key].get('survivor_delta',{}),flush=True)
np.savez_compressed('results/probe.npz',central=central,random=random,**arrays)
Path('results/probe.json').write_text(json.dumps(summary,indent=2)+'\n')
