"""Build compact exact lower-flip blocks and preserve larger selected states."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from run import GEOMETRY,KEY,atomic_json

def run(*args):
    exe=HERE/'packed'
    subprocess.run([str(exe),*map(str,args)],check=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('N',type=int,choices=[48,60])
    parser.add_argument('--checkpoint',type=int,default=3)
    parser.add_argument('--which',choices=['ground','response','both'],default='both')
    parser.add_argument('--complete-even',type=int,default=6)
    parser.add_argument('--complete-odd',type=int,default=7)
    args=parser.parse_args()
    nc,l1,l2,k=GEOMETRY[args.N]
    baseline=ROOT/f'results/N{args.N}_A6/stage_{args.checkpoint:03d}.npz'
    out=HERE/f'N{args.N}_full{args.complete_even}_{args.complete_odd}'
    out.mkdir(exist_ok=True)
    config=dict(N=args.N,checkpoint=args.checkpoint,
                even=args.complete_even,odd=args.complete_odd)
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text())==config
    else:atomic_json(out/'config.json',config)
    with np.load(baseline) as old:
        for name,par,cap,ki in [('ground',0,args.complete_even,0),
                              ('response',1,args.complete_odd,k)]:
            if args.which not in ('both',name):continue
            stem=out/name
            if Path(str(stem)+'.bits').exists():continue
            full=out/'full_seed.bin'
            run('seed',nc,l1,l2,ki,par,cap,full)
            old_new=old['next_ground' if name=='ground' else 'next_response']
            allkeys=np.union1d(np.fromfile(full,KEY),old_new)
            full.unlink()
            rep=Path(str(stem)+'.rep')
            allkeys.tofile(rep)
            del allkeys,old_new
            run('packed',nc,l1,l2,ki,rep,6.,.1,stem)

if __name__=='__main__':main()
