"""Portable selected-space kagome spectra and omitted-space audits."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from math import gcd
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
EXE=HERE/('backend.exe' if os.name=='nt' else 'backend')
KEY=np.dtype([('occ','<u8'),('two','<u8')])
GEOMETRY={12:(4,1,2,1),24:(8,1,6,2),36:(12,1,10,3),48:(16,1,10,4),60:(20,1,6,5)}
PERIODS={12:((2,-1),(0,2)),24:((2,1),(-2,3)),36:((2,1),(-2,5)),
         48:((-4,2),(-2,5)),60:((-4,4),(2,3))}
WINDOW=(9.15,10.40)
A_DEFAULT=6.
DELTA=6.1

def backend(op,geo,k,*args,quiet=False):
    p=subprocess.run([str(EXE),op,*map(str,geo),str(k),*map(str,args)],
                     check=True,capture_output=quiet,text=True)
    if quiet and p.stdout.strip():print(p.stdout.strip(),flush=True)

def binary(path,dtype):
    return np.fromfile(path,dtype=dtype)

def atomic_json(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(path)

def save_npz(path,**values):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as file:np.savez(file,**values)
    temp.replace(path)

def matrix(prefix):
    col=np.memmap(str(prefix)+'.ptr',np.int64,mode='r')
    row=np.memmap(str(prefix)+'.rows',np.int32,mode='r')
    data=np.memmap(str(prefix)+'.data',np.complex128,mode='r')
    return csc_matrix((data,row,col),shape=(len(col)-1,len(col)-1),copy=False)

def seed(geo,k,p,m,path):
    backend('seed',geo,k,p,m,path)
    return binary(path,KEY)

def warm_vec(old_keys,new_keys,vector):
    shape=(len(new_keys),)+vector.shape[1:]
    ans=np.zeros(shape,dtype=complex)
    idx=np.searchsorted(new_keys,old_keys)
    assert np.array_equal(new_keys[idx],old_keys)
    ans[idx]=vector
    return ans

def ground_or_response(geo,k,args,keys,previous,path,n,random):
    keys.tofile(str(path)+'.bin')
    backend('matrix',geo,k,str(path)+'.bin',args.A,DELTA-args.A,path)
    H=matrix(path)
    seedvec=previous if previous is not None else random.normal(size=len(keys)).astype(complex)
    seedvec=seedvec+1e-5*random.normal(size=len(keys))/np.sqrt(len(keys))
    e,v=eigsh(H,k=n,which='SA',ncv=min(len(keys),max(17,2*n+5)),tol=args.tol,
              maxiter=3500,v0=seedvec)
    idx=np.argsort(e);e=e[idx];v=v[:,idx]
    residual=np.linalg.norm(H@v-v*e,axis=0)
    if max(residual)>2e-6:raise RuntimeError(f'Ritz residual too large: {residual}')
    del H
    for ext in ('.data','.rows','.ptr'):
        Path(str(path)+ext).unlink()
    return e,v,residual,binary(str(path)+'.m',np.uint8)

def combine(blocks):
    partial=float(np.sqrt(sum(r['squared_norm'] for r in blocks)))
    tail=max(r['omitted_parent_bound'] for r in blocks)
    out=dict(partial=partial,exact_partition_lower=max(0.,partial-tail),
             parent_omission_upper=tail,completed_buckets=[r['bucket'] for r in blocks],
             total_buckets=blocks[0]['buckets'])
    if len(blocks)==blocks[0]['buckets']:
        out['external_upper']=partial+tail
    estimate=[x for r in blocks for x in r.get('sketch_norms',[])]
    if estimate:
        out['external_sketch_estimate']=float(np.median(estimate))
        out['sketch_range']=[float(min(estimate)),float(max(estimate))]
    return out

def one_audit(geo,k,basis,vec,folder,args,indices,budget,cap):
    folder.mkdir(parents=True,exist_ok=True)
    blocks=[]
    proposals=[]
    shell=[]
    for j,part in enumerate(indices):
        stem=folder/f'b{part:03d}'
        backend('audit',geo,k,basis,vec,part,args.buckets,budget,cap,args.threshold,int(j==0),
                args.cap_entries,stem)
        meta=json.loads(Path(str(stem)+'.json').read_text())
        blocks.append(meta)
        if budget:
            proposals.append((binary(str(stem)+'.next',KEY),binary(str(stem)+'.score',np.float64)))
            if args.reserve_top_shell:
                shell.append((binary(str(stem)+'.top',KEY),binary(str(stem)+'.top_score',np.float64)))
    keys=np.empty(0,KEY)
    if proposals:
        allkeys=np.concatenate([p[0] for p in proposals])
        scores=np.concatenate([p[1] for p in proposals])
        keys=allkeys[np.argsort(scores)[-budget:]]
        if shell:
            topkeys=np.concatenate([p[0] for p in shell])
            topscores=np.concatenate([p[1] for p in shell])
            quota=min(int(budget*args.reserve_top_shell),len(topkeys))
            if quota:
                forced=topkeys[np.argsort(topscores)[-quota:]]
                ordered=keys[::-1]
                other=ordered[~np.isin(ordered,forced)]
                keys=np.concatenate([forced,other[:budget-quota]])
    return combine(blocks),keys

def describe(E,W,norms,vectors,weights,res):
    rows=[]
    for j,energy in enumerate(E):
        p=abs(W[j].reshape(3,2))**2
        total=p.sum(axis=1)
        eta=np.divide(p[:,1]-p[:,0],total,out=np.zeros(3),where=total>1e-18)
        rows.append(dict(index=j,energy=float(energy),eta=eta.tolist(),
          intensity=float(total.sum()/2),W_B_plus=float(p[1,0]),
          B_plus_projected_source_fraction=float(p[1,0]/max(norms[2],1e-30)),
          W_by_site_pm=p.tolist(),amplitude_real=W[j].real.tolist(),amplitude_imag=W[j].imag.tolist(),
          three_flip_projection=float(np.linalg.norm(vectors[weights==3,j])**2),
          internal_residual=float(res[j])))
    return rows

def identify(rows):
    eligible=[p for p in rows if WINDOW[0]<p['energy']<WINDOW[1] and
             p['W_B_plus']>1e-7 and p['eta'][1]<0 and min(p['eta'][::2])>0]
    target=sorted(sorted(eligible,key=lambda p:p['W_B_plus'],reverse=True)[:2],key=lambda p:p['energy'])
    return [p['index'] for p in target]

def complete_dimension(cells,k,parity,cap):
    """Character projection of all spin-flip product states through cap."""
    total=0
    for r in range(cells):
        orbit_cells=gcd(cells,r)
        repetitions=cells//orbit_cells
        coeff=[1]
        for _ in range(3*orbit_cells):
            nxt=[0]*(len(coeff)+2)
            for j,n in enumerate(coeff):
                for add in range(3):
                    nxt[j+add]+=n
            coeff=nxt
        trace=sum(coeff[m//repetitions] for m in range(parity,cap+1,2)
                  if m%repetitions==0 and m//repetitions<len(coeff))
        character=(1,0,-1,0)[r%4] if k else 1
        total+=trace*character
    assert total%cells==0
    return total//cells

def protocol(args):
    nc,l1,l2,k=GEOMETRY[args.N];geo=nc,l1,l2
    output=Path(args.output).resolve()/f'N{args.N}_A{args.A:g}'
    output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(4815)
    start=time.monotonic()
    stages=sorted(output.glob('stage_*.json'))
    even_count=complete_dimension(nc,0,0,args.full_even)
    odd_count=complete_dimension(nc,k,1,args.full_odd)
    if max(even_count,odd_count)>args.full_seed_limit:
        raise ValueError(f'Requested complete seeds have {even_count:,} and {odd_count:,} states. '
                         'Use the adaptive additions or explicitly raise --full-seed-limit.')
    if max(even_count,odd_count)>=2**31:
        raise ValueError('Complete seed exceeds sparse int32 row representation.')
    print(f'Complete seed dimensions {even_count:,}, {odd_count:,}',flush=True)
    with tempfile.TemporaryDirectory(prefix='work_',dir=output) as work:
        tmp=Path(work)
        G=tmp/'ground';R=tmp/'response';B=tmp/'source'
        if stages:
            recent=json.loads(stages[-1].read_text())
            step=recent['stage']+1
            with np.load(output/f"stage_{step-1:03d}.npz") as z:
                rg=z['next_ground'];re=z['next_response']
                g=warm_vec(z['ground_rep'],rg,z['ground'])
                v=warm_vec(z['response_rep'],re,z['vectors']).sum(axis=1)
            if args.merge_complete:
                more_g=seed(geo,0,0,args.full_even,tmp/'extra_ground')
                more_e=seed(geo,k,1,args.full_odd,tmp/'extra_response')
                united_g=np.union1d(rg,more_g)
                united_e=np.union1d(re,more_e)
                g=warm_vec(rg,united_g,g);v=warm_vec(re,united_e,v)
                rg,re=united_g,united_e
        else:
            step=0
            rg=seed(geo,0,0,args.full_even,tmp/'gseed')
            re=seed(geo,k,1,args.full_odd,tmp/'eseed')
            g=v=None
        target_count=step+args.stages
        while step<target_count:
            print(f'N{args.N} stage {step}: ground {len(rg):,}, response {len(re):,}',flush=True)
            Eg,U,gres,mg=ground_or_response(geo,0,args,rg,g,G,1,rng)
            g=U[:,0]
            Ee,V,eres,me=ground_or_response(geo,k,args,re,v,R,args.poles,rng)
            g.tofile(str(G)+'.vec')
            backend('source',geo,k,str(G)+'.bin',str(R)+'.bin',str(G)+'.vec',B)
            source=np.memmap(B,np.complex128,'r',shape=(len(re),6))
            W=V.conj().T@source
            norms=np.sum(abs(source)**2,axis=0)
            del source
            rows=describe(Ee-Eg[0],W,norms,V,me,eres)
            chosen=identify(rows)
            print('Low levels',[(round(p['energy'],5),round(p['W_B_plus'],7),
                                 round(p['eta'][1],3)) for p in rows],flush=True)
            selected_by_weight=sorted((p for p in rows if WINDOW[0]<p['energy']<WINDOW[1]),
                                      key=lambda p:p['W_B_plus'],reverse=True)
            active=sorted(set(chosen+[p['index'] for p in selected_by_weight[:min(2,args.targets)] ]))
            if not active:active=list(range(1,min(3,len(rows))))
            # Save the spectrum even if the more expensive external audit is
            # interrupted. The completed checkpoint is written after the audit.
            record=dict(N=args.N,A=args.A,h=DELTA-args.A,J=1,F=1,q_dot_a=[np.pi/2,np.pi],
                        periods=PERIODS[args.N],stage=step,ground_dimension=len(rg),
                        response_dimension=len(re),ground_counts=np.bincount(mg).tolist(),
                        response_counts=np.bincount(me).tolist(),ground_energy=float(Eg[0]),
                        mean_Sz=float(1-abs(g)**2@mg/args.N),ground_Ritz_residual=float(gres[0]),
                        retained_source_norms=norms.tolist(),window=WINDOW,
                        response_covers_window=bool(Ee[-1]-Eg[0]>WINDOW[1]),doublet_indices=chosen,
                        poles=rows)
            if len(chosen)==2:
                low,high=[rows[i] for i in chosen]
                record['split']=high['energy']-low['energy']
            atomic_json(output/f'pending_{step:03d}.json',record)
            indices=[(step*args.sample_buckets+j)%args.buckets for j in range(args.sample_buckets)]
            log=tmp/'audit'
            gg,next_g=one_audit(geo,0,str(G)+'.bin',str(G)+'.vec',log/'g',args,indices,args.add//2,args.max_even)
            record['ground_external']=gg
            next_e=[]
            for j in active:
                vec=tmp/f'v{j}.bin';V[:,j].tofile(vec)
                audit,possible=one_audit(geo,k,str(R)+'.bin',vec,log/f'e{j}',args,indices,args.add,args.max_odd)
                rows[j]['external']=audit
                next_e.append(possible)
                print('Exterior',j,audit,flush=True)
            if len(chosen)==2:
                audits=[rows[j]['external'] for j in chosen]
                record['sum_lower_over_split']=sum(a['exact_partition_lower'] for a in audits)/record['split']
                record['sum_sketch_over_split']=sum(a['external_sketch_estimate'] for a in audits)/record['split']
            nr_g=np.union1d(rg,next_g);nr_e=np.unique(np.concatenate([re,*next_e]))
            keep=np.unique(np.r_[0,active]).astype(int)
            if args.normalize:
                backend('source-norm',geo,k,str(G)+'.bin',str(G)+'.vec',tmp/'norms')
                full=binary(tmp/'norms',np.float64)
                assert full.shape==(6,) and np.all(full>=norms-1e-8)
                record['complete_source_norms_of_trial_ground']=full.tolist()
                for row in rows:
                    row['B_plus_complete_trial_fraction']=row['W_B_plus']/max(1e-30,full[2])
            save_npz(output/f'stage_{step:03d}.npz',ground_rep=rg,response_rep=re,
                     next_ground=nr_g,next_response=nr_e,ground=g,vectors=V[:,keep],vector_indices=keep)
            record['elapsed_seconds_this_run']=time.monotonic()-start
            atomic_json(output/f'stage_{step:03d}.json',record)
            (output/f'pending_{step:03d}.json').unlink()
            shutil.rmtree(log)
            g=warm_vec(rg,nr_g,g);v=warm_vec(re,nr_e,V[:,keep]).sum(axis=1)
            rg,re=nr_g,nr_e
            print('Completed stage',step,'split',record.get('split'),'time',record['elapsed_seconds_this_run'],flush=True)
            step+=1

def full_auditing(args):
    stem=Path(args.checkpoint).resolve().with_suffix('')
    with np.load(stem.with_suffix('.npz')) as z:
        rg=z['ground_rep'];re=z['response_rep'];g=z['ground']
        V=z['vectors'];ids=z['vector_indices']
    record=json.loads(stem.with_suffix('.json').read_text())
    N=record['N'];nc,l1,l2,k=GEOMETRY[N];geo=nc,l1,l2
    out=stem.parent/f'{stem.name}_audit_b{args.buckets}_t{args.threshold:g}'
    out.mkdir(exist_ok=True)
    digest=hashlib.sha256(stem.with_suffix('.json').read_bytes()).hexdigest()
    check=out/'source.json'
    if check.exists():assert json.loads(check.read_text())['source_sha256']==digest
    else:atomic_json(check,dict(source_sha256=digest))
    with tempfile.TemporaryDirectory(prefix='exact_',dir=out) as work:
        wo=Path(work)
        rb=wo/'response';gb=wo/'ground';re.tofile(rb);rg.tofile(gb)
        candidates=[('ground',0,gb,g)]
        for j in record['doublet_indices']:
            i=int(np.flatnonzero(ids==j)[0])
            candidates.append((str(j),k,rb,V[:,i]))
        result={}
        for label,ki,basis,v in candidates:
            dest=out/label;dest.mkdir(exist_ok=True)
            filepath=wo/f'v_{label}';v.tofile(filepath)
            for j in range(args.start,min(args.buckets,args.stop)):
                prefix=dest/f'b{j:03d}'
                if not Path(str(prefix)+'.json').exists():
                    backend('audit',geo,ki,basis,filepath,j,args.buckets,0,11,args.threshold,
                            j==0,args.cap_entries,prefix)
            rows=[json.loads(f.read_text()) for f in sorted(dest.glob('b*.json'))]
            result[label]=combine(rows)
            print(label,result[label],flush=True)
        result['split']=record.get('split')
        if record.get('split'):
            a,b=(result[str(j)] for j in record['doublet_indices'])
            result['sum_external_lower_over_split']=(a['exact_partition_lower']+b['exact_partition_lower'])/record['split']
            if 'external_upper' in a and 'external_upper' in b:
                radius=sum(p['internal_residual']+result[str(i)]['external_upper']
                           for i,p in enumerate(record['poles']) if i in record['doublet_indices'])
                result['finite_eigenvalue_intervals_disjoint']=radius<record['split']
        atomic_json(out/'summary.json',result)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    s=sub.add_parser('solve')
    s.add_argument('N',type=int,choices=GEOMETRY)
    s.add_argument('--output',default='results')
    s.add_argument('--A',type=float,default=A_DEFAULT)
    s.add_argument('--stages',type=int,default=2)
    s.add_argument('--merge-complete',action='store_true')
    s.add_argument('--full-seed-limit',type=int,default=40000000)
    s.add_argument('--full-even',type=int,default=4)
    s.add_argument('--full-odd',type=int,default=5)
    s.add_argument('--max-even',type=int,default=8)
    s.add_argument('--max-odd',type=int,default=9)
    s.add_argument('--reserve-top-shell',type=float,default=0.)
    s.add_argument('--add',type=int,default=70000)
    s.add_argument('--poles',type=int,default=8)
    s.add_argument('--targets',type=int,default=2)
    s.add_argument('--tol',type=float,default=2e-9)
    s.add_argument('--sample-buckets',type=int,default=1)
    s.add_argument('--normalize',action='store_true')
    a=sub.add_parser('audit')
    a.add_argument('checkpoint')
    a.add_argument('--start',type=int,default=0)
    a.add_argument('--stop',type=int,default=1000)
    for p in (a,s):
        p.add_argument('--buckets',type=int,default=16)
        p.add_argument('--threshold',type=float,default=0.)
        p.add_argument('--cap-entries',type=int,default=6500000)
    opt=parser.parse_args()
    if not EXE.exists():parser.error('Compile backend.cpp before running this command.')
    if opt.command=='solve':
        if not (1<=opt.sample_buckets<=opt.buckets):
            parser.error('Use at least one, and at most --buckets, sample buckets.')
        if opt.full_even%2 or opt.full_odd%2!=1 or min(opt.full_even,opt.full_odd)<1:
            parser.error('Use a positive even ground cutoff and an odd response cutoff.')
        if not (0<=opt.reserve_top_shell<=.5):
            parser.error('--reserve-top-shell must lie between 0 and 0.5.')
        if not (0<=opt.A<DELTA):
            parser.error('Choose 0≤A<6.1 to keep a positive longitudinal field.')
    with threadpool_limits(limits=1):
        if opt.command=='solve':protocol(opt)
        else:full_auditing(opt)

if __name__=='__main__':
    main()
