import json,itertools
from pathlib import Path
import numpy as np
from experiment import simulate,METRICS
seeds=list(range(34001,34065)); arrays={}; summary=[]; cells={}
for idx,(rate,mode) in enumerate(itertools.product([.45,.15],['open','shared','no_teach'])):
    v,i,t,j,q=simulate(seeds,180,16,mode,study_rate=rate)
    fv,fi,ft,fj,_=simulate(seeds,48,16,mode,pretrained=q,random_start=800000,study_rate=rate)
    late=v[:,-30:].mean(1); frozen=fv.mean(1)
    cells[(rate,mode)]=(late,frozen,fi.mean(1))
    arrays.update({f'{idx}_v':v,f'{idx}_i':i,f'{idx}_t':t,f'{idx}_j':j,f'{idx}_q':q,f'{idx}_fv':fv,f'{idx}_fi':fi,f'{idx}_ft':ft,f'{idx}_fj':fj})
    summary.append(dict(cell=idx,study_rate=rate,mode=mode,late=dict(zip(METRICS,late.mean(0).tolist())),frozen=dict(zip(METRICS,frozen.mean(0).tolist()))))
    print(rate,mode,'frozen',' '.join(f'{m}={x:.3f}' for m,x in zip(METRICS,frozen.mean(0))),flush=True)
contrasts=[]
for rate in [.45,.15]:
 for mode in ['open','shared']:
    x=cells[(rate,mode)];y=cells[(rate,'no_teach')]
    d=x[1]-y[1];h=1.96*d.std(0,ddof=1)/np.sqrt(len(d)); i=x[2]-y[2]
    c=dict(rate=rate,mode=mode,paired={m:dict(delta=float(v),lo=float(v-w),hi=float(v+w)) for m,v,w in zip(METRICS,d.mean(0),h)},all_agents_strict_both=int(((i[:,:,0]>0)&(i[:,:,1]>0)).all(1).sum()))
    contrasts.append(c);print('vs no teach',rate,mode,'return',c['paired']['return'],'options',c['paired']['solo_options'],'all',c['all_agents_strict_both'],flush=True)
np.savez_compressed('results/diagnostic.npz',seeds=seeds,**arrays)
Path('results/diagnostic.json').write_text(json.dumps(dict(cells=summary,contrasts=contrasts),indent=2)+'\n')
