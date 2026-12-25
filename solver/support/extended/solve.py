"""Solve the packed complete-floor matrix with a small Lanczos workspace."""
import argparse,ctypes,json,sys,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigsh
from threadpoolctl import threadpool_limits
from prepare import HERE,ROOT,run
sys.path.insert(0,str(ROOT))
from run import GEOMETRY,KEY,atomic_json

def spill_width(bits):
    if bits <= 26:
        return 0
    if bits <= 28:
        return 1 << (bits - 27)
    return 4 if bits <= 30 else 8

class Packed:
    def __init__(self,prefix,threads):
        self.pointer=np.memmap(str(prefix)+'.p',np.uint64,'r')
        self.words=np.memmap(str(prefix)+'.pack',np.uint32,'r')
        self.diagonal=np.memmap(str(prefix)+'.diag',np.float64,'r')
        self.coeff=np.fromfile(str(prefix)+'.values',np.complex128)
        self.bits=int(np.fromfile(str(prefix)+'.bits',np.int32)[0])
        self.spill = spill_width(self.bits)
        self.codes = np.memmap(str(prefix) + '.codes', np.uint8, 'r') if self.spill else None
        if self.codes is not None and len(self.codes) != (len(self.words) * self.spill + 7) // 8:
            raise ValueError(f'Packed coefficient sidecar size mismatch for {prefix}')
        self.n=len(self.diagonal);self.threads=threads
        self.lib=ctypes.CDLL(str(HERE/('libpacked.dylib' if sys.platform=='darwin' else 'libpacked.so')))
        T=ctypes.c_void_p
        arguments = [ctypes.c_size_t,ctypes.c_int,T,T,T,T,ctypes.c_int,T,T,ctypes.c_int]
        self.mv32, self.mv64 = ((self.lib.mv32_codes, self.lib.mv64_codes) if self.spill
                                else (self.lib.mv32, self.lib.mv64))
        self.extra_arguments = (self.codes.ctypes.data,) if self.spill else ()
        for f in (self.mv32, self.mv64):
            f.argtypes = arguments + ([T] if self.spill else [])
            f.restype=None
        assert int(self.pointer[-1])==len(self.words)
        self.calls=0;self.started=time.monotonic()
    def multiply(self,x,dtype):
        x=np.ascontiguousarray(x,dtype=dtype).ravel()
        y=np.empty_like(x)
        fun=self.mv32 if dtype==np.complex64 else self.mv64
        fun(self.n,self.bits,self.pointer.ctypes.data,self.words.ctypes.data,
            self.diagonal.ctypes.data,self.coeff.ctypes.data,len(self.coeff),x.ctypes.data,
            y.ctypes.data,self.threads,*self.extra_arguments)
        self.calls+=1
        if self.calls%20==0:
            print(self.n,'matvec',self.calls,round(time.monotonic()-self.started,1),'s',flush=True)
        return y
    def oper(self):
        return LinearOperator((self.n,self.n),dtype=np.complex64,
                              matvec=lambda x:self.multiply(x,np.complex64))

def particular(folder,label,checkpoint,threads,engine="cpu",poles=3):
    stem=folder/label
    flag=Path(str(stem)+'.e.json')
    if flag.exists():return json.loads(flag.read_text())
    P=Packed(stem,threads)
    keys=np.memmap(str(stem)+'.rep',KEY,'r')
    v0=np.zeros(P.n,np.complex64)
    if checkpoint.is_dir():
        old=np.memmap(checkpoint/f'{label}.rep',KEY,mode='r')
        previous=np.memmap(checkpoint/f'{label}.v',np.complex64,mode='r').reshape(len(old),-1)
        for start_batch in range(0,len(old),2**20):
            batch=slice(start_batch,start_batch+2**20)
            indices=np.searchsorted(keys,old[batch])
            if np.any(indices>=P.n) or not np.array_equal(keys[indices],old[batch]):
                raise ValueError('Previous basis must be a subset of the new basis')
            v0[indices]=previous[batch].sum(axis=1)
    else:
        with np.load(checkpoint) as z:
            if label=='ground':old,previous=z['ground_rep'],z['ground']
            else:old,previous=z['response_rep'],z['vectors'].sum(axis=1)
            ids=np.searchsorted(keys,old)
            if np.any(ids>=P.n) or not np.array_equal(keys[ids],old):
                raise ValueError('Checkpoint basis must be a subset of the new basis')
            v0[ids]=previous.astype(np.complex64)
    start=time.monotonic()
    print(label,'dimension',P.n,'packed bytes',P.words.nbytes,'initial matvec',flush=True)
    trial=P.multiply(v0,np.complex64)
    print(label,'first matvec seconds',time.monotonic()-start,flush=True)
    del trial
    n=1 if label=='ground' else poles
    if engine=='cuda':
        from cuda_solver import cuda_eigh
        eig,vec=cuda_eigh(P,v0,n,max(16,2*n+5))
    else:
        eig,vec=eigsh(P.oper(),k=n,which='SA',v0=v0,ncv=max(7,2*n+3),
                      tol=1e-6,maxiter=1300)
    order=np.argsort(eig)
    vec=vec[:,order]
    del v0
    values,resid=[],[]
    for j in range(n):
        v=vec[:,j].astype(np.complex128)
        v/=np.linalg.norm(v)
        acted=P.multiply(v,np.complex128)
        e=float(np.vdot(v,acted).real)
        values.append(e);resid.append(float(np.linalg.norm(acted-e*v)))
        vec[:,j]=v
    vec.astype(np.complex64,copy=False).tofile(str(stem)+'.v')
    info=dict(dimension=P.n,energies=values,inner_residual=resid,
              matvecs=P.calls,engine=engine,seconds=time.monotonic()-start)
    if label=='ground':
        m=np.memmap(str(stem)+'.m',np.uint8,'r')
        info['mean_Sz']=float(1.-np.dot(abs(vec[:,0])**2,m)/json.loads((folder/'config.json').read_text())['N'])
    atomic_json(flag,info)
    print(label,info,flush=True)
    return info

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--which',choices=['ground','response','both','sources'],default='both')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--engine',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--poles',type=int,default=3)
    args=parser.parse_args()
    folder=args.folder.resolve();config=json.loads((folder/'config.json').read_text())
    N=config['N'];nc,l1,l2,k=GEOMETRY[N]
    if 'warm_start' in config:
        checkpoint=folder.parent/config['warm_start']
    else:
        checkpoint=ROOT/f'results/N{N}_A6/stage_{config["checkpoint"]:03d}.npz'
    for name in ['ground','response']:
        if args.which in ('both',name):particular(folder,name,checkpoint,args.threads,args.engine,args.poles)
    if args.which not in ('both','sources'):return
    g=json.loads((folder/'ground.e.json').read_text());e=json.loads((folder/'response.e.json').read_text())
    stem=folder/'source'
    run('compact-source',nc,l1,l2,k,folder/'ground.rep',folder/'response.rep',
        folder/'ground.v',folder/'response.v',len(e['energies']),stem,args.threads)
    amp=np.fromfile(str(stem)+'.amp',np.complex128).reshape(-1,3,2)
    norm=float(np.fromfile(str(stem)+'.norm',np.float64)[0])
    power=abs(amp)**2
    numerator=power[:,:,1]-power[:,:,0]
    eta=np.divide(numerator,power.sum(axis=2),out=np.zeros_like(numerator),where=power.sum(axis=2)>0)
    result=dict(N=N,config=config,ground=g,response=e,source_norm_B_plus=norm,transitions=[],
                covers_target_window=bool(e['energies'][-1]-g['energies'][0]>10.4))
    for i,x in enumerate(e['energies']):
        result['transitions'].append(dict(index=i,energy=x-g['energies'][0],eta=eta[i].tolist(),
                    Bplus_weight=float(abs(amp[i,1,0])**2),
                    Bplus_fraction=float(abs(amp[i,1,0])**2/norm),
                    amplitude_real=amp[i].real.tolist(),amplitude_imag=amp[i].imag.tolist()))
    atomic_json(folder/'response.json',result)
    print('Full-floor response',result['transitions'],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
