"""Error of the learned map F_c(z) vs the true map T_K, as a function of distance from the actual next state
z_L = T_K(z_{L-1}). In training z_t is always T(z_{t-1}), so inputs away from z_L are counterfactual.
Usage: python scripts/analyze_local_chart.py"""
import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch,numpy as np
torch.set_num_threads(2)
from kamgpt.model import OrbitGPT
from kamgpt.learned_map import LearnedMap
from kamgpt.stdmap import orbits,label_orbits,TWO_PI
def T(z,K):
    p=z[:,1]+K*np.sin(z[:,0]); return np.stack([z[:,0]+p,p],1)
def wrapd(a): return (a+np.pi)%TWO_PI-np.pi
bins=np.array([0,0.003,0.01,0.03,0.1,0.3,1,3.2])
for run in ('cont_symp_hiddenK','cont_circ_hiddenK'):
    ck=torch.load(f'runs/{run}/ckpt.pt',weights_only=False)
    m=OrbitGPT(**ck['cfg']); m.load_state_dict(ck['model'])
    print(run)
    for K in (0.7,0.97,1.4):
        acc=[[] for _ in bins[1:]]
        for seed in range(6):
            rng=np.random.default_rng(200+seed)
            q0=rng.uniform(0,TWO_PI,400);p0=rng.uniform(0,TWO_PI,400)
            lab=label_orbits(q0,p0,np.full(400,K),N=5000)
            for kind in (0,1,2):
                idx=np.where(lab['kind']==kind)[0]
                if len(idx)==0: continue
                i=idx[0]; L=64
                o=orbits(q0[i:i+1],p0[i:i+1],np.array([K]),L+1)[0]
                lm=LearnedMap(m,o[:L])
                zs=np.mod(o[L],TWO_PI)                  # the actual next state z_L = T(z_{L-1})
                r=np.concatenate([[0],np.logspace(-3.5,np.log10(3),40)])
                ang=rng.uniform(0,TWO_PI,len(r))
                Z=zs[None]+r[:,None]*np.stack([np.cos(ang),np.sin(ang)],1)
                with torch.no_grad(): F=lm.F(torch.tensor(Z)).numpy()
                e=np.linalg.norm(wrapd(F-T(Z,K)),axis=1)
                for j,(a,b) in enumerate(zip(bins[:-1],bins[1:])):
                    acc[j]+=list(e[(r>=a)&(r<b)])
        print(f'  K={K}: median |F_c(z)-T_K(z)| vs |z - z_L|  ', ' '.join(f'[{a:g},{b:g}):{np.median(x):.4f}' for a,b,x in zip(bins[:-1],bins[1:],acc)))
