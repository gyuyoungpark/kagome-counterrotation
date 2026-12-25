"""Combine individually exact exterior coordinate buckets and tail bounds."""
import argparse,json,math,subprocess,sys
from pathlib import Path
from prepare import HERE,ROOT
sys.path.insert(0,str(ROOT))
from run import GEOMETRY,atomic_json

def targets(spectra):
    response=[x for x in spectra['transitions']
              if min(x['eta'][::2])>0 and x['eta'][1]<0
              and x['Bplus_weight']>1e-7 and 9.15<x['energy']<10.4]
    return sorted(sorted(response,key=lambda x:x['Bplus_weight'],reverse=True)[:2],
                  key=lambda x:x['energy'])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--buckets',type=int,default=128)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=1)
    p.add_argument('--threshold',type=float,default=2e-7)
    p.add_argument('--mode',choices=['both','response','ground'],default='both')
    args=p.parse_args()
    dir=args.folder.resolve()
    config=json.loads((dir/'config.json').read_text())
    spectra=json.loads((dir/'response.json').read_text())
    N=config['N'];nc,l1,l2,k=GEOMETRY[N]
    response=targets(spectra)
    entries=[]
    if args.mode in ('both','ground'):entries.append(('ground',1,0,0,config['even']))
    if args.mode in ('both','response'):
        entries.extend(('response',len(spectra['transitions']),x['index'],k,config['odd']) for x in response)
    out=dir/f'audit_b{args.buckets}_t{args.threshold:g}'
    out.mkdir(exist_ok=True)
    result={}
    for label,n,j,ki,cap in entries:
        dest=out/f'{label}_{j}'
        dest.mkdir(exist_ok=True)
        for b in range(args.start,min(args.stop,args.buckets)):
            f=dest/f'part_{b:04d}.json'
            if f.exists():continue
            print(f'N{N} {label} {j}, bucket {b}/{args.buckets}',flush=True)
            tmp=f.with_suffix('.tmp')
            command=[HERE/'floor_audit',nc,l1,l2,ki,dir/f'{label}.rep',dir/f'{label}.v',
                    n,j,cap,args.buckets,b,args.threshold,args.threads,tmp,int(b==0)]
            subprocess.run(list(map(str,command)),check=True)
            tmp.replace(f)
        rows=[json.loads(f.read_text()) for f in sorted(dest.glob('part_*.json'))]
        if not rows:continue
        norm=math.sqrt(sum(r['sample_norm_raw']**2 for r in rows))
        err=max(r['dropped_vector_bound'] for r in rows)
        r=dict(external_lower=max(0.,norm-err),audited_buckets=len(rows),total_buckets=args.buckets,
               omitted_parent_bound=err)
        if len(rows)==args.buckets:r['external_upper']=norm+err
        if rows[0].get('sketch_norms'):r['sketch_norms']=rows[0]['sketch_norms']
        result[f'{label}_{j}']=r
        print(label,j,r,flush=True)
    if len(response)==2 and all(f'response_{x["index"]}' in result for x in response):
        gap=response[1]['energy']-response[0]['energy']
        audits=[result[f'response_{x["index"]}'] for x in response]
        result['split']=gap
        result['sum_external_lower_over_split']=sum(r['external_lower'] for r in audits)/gap
        if all('external_upper' in r for r in audits):
            inner=[spectra['response']['inner_residual'][x['index']] for x in response]
            total=sum(r['external_upper']+v for r,v in zip(audits,inner))
            result['residual_intervals_disjoint']=total<gap
    atomic_json(out/'summary.json',result)
if __name__=='__main__':main()
