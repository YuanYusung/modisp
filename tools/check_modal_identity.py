"""Compare native mode identification to independently assembled P/SV fields.

Without arguments, capture and judge on one host. For a CUDA installation
without SciPy, use --capture FILE on the device host, then --judge FILE on a
host with SciPy. The NPZ retains each adjacent pair's independent overlap
matrix and the corresponding native branch IDs without object/pickle arrays.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
BACKEND = os.environ.get('MODISP_TEST_BACKEND', 'cpu')

PAPER = np.array([[.01,1.55,.18,1.78],[.01,1.8,.35,1.85],[.02,1.,.12,1.5],[0.,2.,.6,1.93]])
LO = np.array([[1,3,1.5,2],[0,6,3.5,2.7]])


def raw_basis(j, c, k, z, family):
    # Column-major displacement/traction at fixed k, c, float64 batched in c.
    h, vp, vs, rho = PAPER[j]
    wave = vs if family else vp
    q2 = k*k*(1-(c/wave)**2)
    q = np.sqrt(abs(q2))
    zz = q[:, None]*z
    if j == 3:
        u = np.exp(-zz); du = -q[:,None]*u
        u=u[...,None]; du=du[...,None]
    else:
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            osc=np.stack([np.cos(zz), np.sin(zz)],axis=-1)
            deriv=q[:,None,None]*np.stack([-np.sin(zz),np.cos(zz)],axis=-1)
            e1=np.exp(-zz);e2=np.exp(q[:,None]*(z-h))
            u=np.where(q2[:,None,None]>=0,np.stack([e1,e2],-1),osc)
            du=np.where(q2[:,None,None]>=0,q[:,None,None]*np.stack([-e1,e2],-1),deriv)
    d=du/k; mu=rho*vs**2
    a=(2*mu*k-rho*c*c*k)[:,None,None]
    return np.stack([-d,-u,-a*u,-2*mu*du] if family else [u,d,2*mu*du,a*u],axis=-2)


def matrix(c,k):
    n=len(c)
    top=[];bottom=[]
    for j,layer in enumerate(PAPER):
        z=np.array([0,layer[0]])
        b=np.concatenate([raw_basis(j,c,k,z,f) for f in range(2)],axis=-1)
        top.append(b[:,0]);bottom.append(b[:,1])
    system=np.zeros((n,14,14))
    system[:,:2,:4]=top[0][:,2:,:]
    for j in range(3):
        r=slice(2+4*j,6+4*j)
        system[:,r,4*j:4*j+4]=bottom[j]
        cols=4 if j<2 else 2
        system[:,r,4*j+4:4*j+4+cols]=-top[j+1]
    # Signs always preserved by positive row equilibration.
    system/=np.max(abs(system),axis=-1,keepdims=True)
    return system


def independent_pair_order(T,c):
    k=2*np.pi/T/c
    counts=[]
    for n in (2305,10001):
        cp=np.linspace(.068,c*(1-5e-7),n)
        signs=np.linalg.slogdet(matrix(cp,k))[0]
        counts.append(np.count_nonzero(np.diff(signs)))
    assert counts[0]==counts[1],counts
    return counts[0]


def profile(t, c):
    k=2*np.pi/t/c
    cp=np.array([c])
    _,_,vt=np.linalg.svd(matrix(cp,k)[0])
    x=vt[-1]
    values=[]
    for j,(h,_,_,rho) in enumerate(PAPER):
        z=(abscissa+1)*.5*(h if j<3 else .3)
        qw=weights*.5*(h if j<3 else .3)*rho
        basis=np.concatenate([raw_basis(j,cp,k,z,f)[0] for f in range(2)],axis=-1)
        u=(basis[:,:2,:]@x[4*j:4*j+basis.shape[-1]])*np.sqrt(qw[:,None])
        values.extend(u.ravel().tolist())
    values=np.array(values)
    return values/np.linalg.norm(values)


def linked(old, new):
    if new<0 or old<0:return 0,0,1
    return (1,0,0) if old==new else (0,1,0)


def phase_and_ids(model, ts,k,wave,**extra):
    from modisp import Solver
    with Solver(backend=BACKEND,accuracy='high',c_tol_rel=1.e-10,identify_modes=True,**extra) as solver:
        return solver(*model.T,ts,nmodes=k,wave=wave)


def capture():
    from modisp import _cpu, _modal, _load_cuda

    # Analytic two-layer SH oscillatory roots have floor(qh/pi+.5) nodes.
    t=np.geomspace(.12,2.,41)
    love=phase_and_ids(LO,t,8,'love')
    c=love.phase_velocity[0]; valid=np.isfinite(c)
    dense_id=love.branch_id[0]
    order=np.where(valid,np.floor(np.sqrt(abs((2*np.pi/t)**2*(1/1.5**2-1/c**2)))/np.pi+.5),-1)
    observed=love.mode_order[0]
    edges=np.array([linked(dense_id[i,j-1],dense_id[i,j]) for j in range(1,len(t)) for i in np.flatnonzero(valid[:,j]&valid[:,j-1])]).sum(axis=0)
    allrows={'love':list(map(int,[valid.sum(),np.count_nonzero((observed==order)&valid),np.count_nonzero((observed<0)&valid),*edges]))}
    # Plus an explicit cap on the velocity interval that removes low modes.
    cropped=phase_and_ids(LO,[.28,.30,.32],4,'love',cmin=1.6)
    co=cropped.mode_order[0]; use=cropped.valid_mask[0] if hasattr(cropped,'valid_mask') else np.isfinite(cropped.phase_velocity[0])
    allrows['crop']=[int(use.sum()),int(np.sum((co<0)&use)),int(np.sum((cropped.branch_id[0]>=0)&use))]
    p=np.array([.28,.3,.32,.3,.28,.32])
    dup=phase_and_ids(LO,p,4,'love')
    deltas=[]
    for name in ('mode_order','branch_id','branch_flags','branch_match_score'):
        a=getattr(dup,name)[0]
        deltas+= [np.array_equal(a[:,i],a[:,j],equal_nan=True) for i,j in [(0,4),(1,3),(2,5)]]
    allrows['duplicates']=[len(deltas),int(sum(deltas))]
    # Retain only 3 of 4 true roots at the middle period, shifting ranks 2/3.
    p=np.array([.28,.30,.32])
    partial=phase_and_ids(LO,p,4,'love')
    raw=partial.phase_velocity.copy()
    raw[0,:,1]=np.r_[raw[0,0,1],raw[0,2:,1],np.nan]
    native=_cpu if BACKEND=='cpu' else _load_cuda()
    f=native.eigenfunctions(*(v[None] for v in LO.T),p,raw,np.empty(0),1,True,0,64*2**20)
    def unexpected(*args): raise AssertionError('isolated analytic modes should not require midpoint')
    ids,_,flags=_modal._track(f,p,unexpected)
    labels=[[0,1,2,3],[0,2,3],[0,1,2,3]]
    recovered=0
    for j,ls in enumerate(labels):
        recovered+=sum(f['order'][0,i,j]==n for i,n in enumerate(ls))
    stable=0
    for n in (0,2,3):
        stable+=len(set(ids[0,ls.index(n),j] for j,ls in enumerate(labels)))==1
    allrows['missing']=[sum(map(len,labels)),int(recovered),int(stable),int(ids[0,1,0]!=ids[0,1,2])]
    p=np.sort(1/np.linspace(60.2,61.,17))
    r=phase_and_ids(PAPER,p,64,'rayleigh')
    c=r.phase_velocity[0];ids=r.branch_id[0];o=r.mode_order[0]
    allrows['periods'] = p
    prev = None
    for j,t in enumerate(p):
        v = np.flatnonzero(np.isfinite(c[:,j]))
        x = np.array([profile(t,c[i,j]) for i in v])
        allrows[f'branch_ids_{j}'] = ids[v,j]
        if prev is not None:
            allrows[f'overlap_{j}'] = np.abs(prev@x.T)**2
        prev = x
    scores=[]
    for j in range(len(p)):
        for i in (13,14):
            ref=independent_pair_order(p[j],c[i,j])
            scores.append(None if o[i,j]<0 else bool(o[i,j]==ref))
    finite = np.isfinite(c)
    allrows['rayleigh_counts'] = [int(finite.sum()), int(np.sum(o[finite]<0)), int(np.sum(ids[finite]<0))]
    allrows['order_counts'] = [scores.count(True), scores.count(False), scores.count(None)]
    allrows['center_orders'] = o[13:15,8].tolist()
    allrows['center_reference'] = [int(independent_pair_order(p[8],c[i,8])) for i in (13,14)]
    return {name: np.asarray(value) for name, value in allrows.items()}


def judge(data):
    from scipy.optimize import linear_sum_assignment

    counts = {name: data[name].tolist() for name in ('love', 'crop', 'duplicates', 'missing')}
    totals = np.zeros(3, dtype=int)
    low_overlap = 0
    for j in range(1, len(data['periods'])):
        overlaps = data[f'overlap_{j}']
        left = data[f'branch_ids_{j-1}']
        right = data[f'branch_ids_{j}']
        oldr, newr = linear_sum_assignment(-overlaps)
        for i, l in zip(oldr, newr):
            if overlaps[i,l] < .65:
                low_overlap += 1
                continue
            totals += linked(left[i], right[l])
    counts['rayleigh'] = [*data['rayleigh_counts'].tolist(), *totals.tolist(), low_overlap,
                          *data['order_counts'].tolist(), data['center_orders'].tolist(),
                          data['center_reference'].tolist()]
    return counts


def summarize():
    return judge(capture())


abscissa,weights=np.polynomial.legendre.leggauss(128)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--capture', type=Path, metavar='FILE', help='save observations as NPZ')
    options.add_argument('--judge', type=Path, metavar='FILE', help='judge a saved NPZ')
    args = parser.parse_args()
    if args.capture:
        with args.capture.open('wb') as output:
            np.savez_compressed(output, **capture())
    elif args.judge:
        with np.load(args.judge, allow_pickle=False) as data:
            print(json.dumps(judge(data), indent=2))
    else:
        print(json.dumps(summarize(), indent=2))
