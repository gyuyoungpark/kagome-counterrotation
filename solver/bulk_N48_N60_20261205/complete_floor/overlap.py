"""Track individual poles by overlap, in addition to their spectral weights."""
import argparse,sys,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare import HERE,ROOT
sys.path.insert(0,str(ROOT))
from run import KEY, atomic_json
from audit import targets

def overlap(ka,va,kb,vb):
    if len(ka)>len(kb):return overlap(kb,vb,ka,va).conj().T
    result=np.zeros((va.shape[1],vb.shape[1]),dtype=np.complex128)
    for lo in range(0,len(ka),2**19):
        hi=min(lo+2**19,len(ka))
        chunk=ka[lo:hi]
        ix=np.searchsorted(kb,chunk)
        exists=ix<len(kb)
        exists[exists]=kb[ix[exists]]==chunk[exists]
        result+=va[lo:hi][exists].astype(np.complex128).conj().T@vb[ix[exists]]
    return result/np.sqrt(column_norm2(va)[:,None]*column_norm2(vb)[None,:])

def column_norm2(vectors):
    result=np.zeros(vectors.shape[1])
    for lo in range(0,len(vectors),2**19):
        chunk=vectors[lo:lo+2**19].astype(np.complex128)
        result+=np.einsum('ij,ij->j',chunk.real,chunk.real)
        result+=np.einsum('ij,ij->j',chunk.imag,chunk.imag)
    return result

def load_trial(N,i):
    p=ROOT/f'results/N{N}_A6/stage_{i:03d}'
    r=json.loads(p.with_suffix('.json').read_text())
    with np.load(p.with_suffix('.npz')) as z:
        ids=z['vector_indices']
        jj=[int(np.flatnonzero(ids==j)[0]) for j in r['doublet_indices']]
        return z['response_rep'],z['vectors'][:,jj]

def projected_old_source(N,stage,transform):
    path=ROOT/f'results/N{N}_A6/stage_{stage:03d}.json'
    r=json.loads(path.read_text())
    norm=r['complete_source_norms_of_trial_ground'][2]
    amplitudes=np.array([complex(r['poles'][j]['amplitude_real'][2],
                                 r['poles'][j]['amplitude_imag'][2])
                         for j in r['doublet_indices']])
    # Decompose the new spectral weights by projecting the old normalized
    # transition source onto the old two-dimensional eigenspace.
    weights=abs(transform.conj().T@amplitudes)**2/norm
    return weights.tolist()

def load_floor(folder):
    spectra=json.loads((folder/'response.json').read_text())
    keys=np.memmap(folder/'response.rep',KEY,mode='r')
    vectors=np.memmap(folder/'response.v',np.complex64,'r',shape=(len(keys),len(spectra['transitions'])))
    return spectra,keys,vectors

def compare(previous,current):
    old,ka,va=load_floor(previous)
    new,kb,vb=load_floor(current)
    if old['N']!=new['N']:
        raise ValueError('State overlaps require the same finite geometry')
    old_poles=targets(old)
    new_poles=targets(new)
    if len(old_poles)!=2 or len(new_poles)!=2:
        raise ValueError('Both runs must resolve two target states to compare peak weights')
    full_overlap=overlap(ka,va,kb,vb)
    matched=full_overlap[np.ix_([p['index'] for p in old_poles],
                               [p['index'] for p in new_poles])]
    squared=abs(matched)**2
    weight_change=[abs(a['Bplus_fraction']-b['Bplus_fraction']) for a,b in zip(old_poles,new_poles)]
    energy_change=[abs(a['energy']-b['energy']) for a,b in zip(old_poles,new_poles)]
    passes=max(weight_change)<=.01 and max(energy_change)<=.005 and min(squared.diagonal())>=.99
    out=dict(N=new['N'],old=old_poles,new=new_poles,squared_overlap=squared.tolist(),
             absolute_fraction_changes=weight_change,absolute_energy_changes=energy_change,
             passes_pairwise_stability_check=bool(passes))
    atomic_json(current/'comparison.json',out)
    print(out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='*')
    args=parser.parse_args()
    if args.folders:
        if len(args.folders)!=2:
            parser.error('Provide the previous and current folders')
        compare(*args.folders)
        return
    out={}
    for N in (48,60):
        steps=sorted((ROOT/f'results/N{N}_A6').glob('stage_*.json'))
        entries=[]
        for i in range(3,len(steps)-1):
            ka,va=load_trial(N,i);kb,vb=load_trial(N,i+1)
            transform=overlap(ka,va,kb,vb)
            entries.append(dict(from_stage=i,to_stage=i+1,squared_overlap=(abs(transform)**2).tolist(),
                                new_weight_from_old_doublet_projection=projected_old_source(N,i,transform)))
        out[f'N{N}']=entries
    full=HERE/'N48_full6_7'
    if (full/'response.json').exists():
        ka,va=load_trial(48,3)
        _,kb,vb=load_floor(full)
        transform=overlap(ka,va,kb,vb)
        out['N48_selected_to_full_floor_squared_overlap']=(abs(transform)**2).tolist()
        out['N48_full_floor_weight_from_old_doublet_projection']=projected_old_source(48,3,transform)
    atomic_json(HERE/'pole_overlap.json',out)
    print(out)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
