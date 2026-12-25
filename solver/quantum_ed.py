"""Direct S=1 kagome finite-spin Hamiltonian, no magnon-number truncation.

Unit cells form a cyclic quotient t=l1*n1+l2*n2 modulo Nc.
T shifts t by +1. Momentum basis has T eigenvalue exp(-ik),
and O_s^pm(k)=sum_t exp(+ikt) S_(t,s)^pm/sqrt(Nc).
Circulation eta=(|d_minus|^2-|d_plus|^2)/sum is positive for
the ordinary transition of H=-h Sz, and negative for local counterrotation.
"""
from pathlib import Path
import json,time,hashlib
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
import check_kagome as classical

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'quantum_ed_20261204'
OUT.mkdir(exist_ok=True)


class Cluster:
    def __init__(self,nc,l):
        self.nc=nc;self.l=np.array(l,int);self.n=3*nc;self.dim=3**self.n
        self.powers=3**np.arange(self.n,dtype=np.int64)
        self.states=np.arange(self.dim,dtype=np.int64)
        self.digits=((self.states[:,None]//self.powers)%3).astype(np.int8)
        translated=self.states.copy();canon=translated.copy()
        base=27**(nc-1)
        def T(x):return (x%base)*27+x//base
        for r in range(1,nc):translated=T(translated);canon=np.minimum(canon,translated)
        reps=np.unique(canon);period=np.zeros(self.dim,np.int8);shift=np.zeros(self.dim,np.int8)
        z=reps.copy()
        for r in range(nc):
            shift[z]=r
            z=T(z)
            period[reps[(z==reps)&(period[reps]==0)]]=r+1
        self.canon=canon;self.period=period[canon];self.shift=shift
        self.reps=reps;self.pairs=[]
        for t in range(nc):
            for a,b,offset,phi in classical.BONDS:
                u=(t+int(self.l@offset))%nc
                self.pairs.append((3*t+a,3*u+b,phi))
        assert len(self.pairs)==6*nc
        self._basis={}

    def basis(self,kindex,parity):
        key=(kindex,parity)
        if key in self._basis:return self._basis[key]
        k=2*np.pi*kindex/self.nc
        allowed=((self.reps%2)==parity)&((kindex*self.period[self.reps])%self.nc==0)
        reps=self.reps[allowed]
        lookup=np.full(self.dim,-1,np.int32);lookup[reps]=np.arange(len(reps))
        row=lookup[self.canon]
        coeff=np.exp(1j*k*self.shift)/np.sqrt(self.period.astype(np.float64))
        coeff[row<0]=0
        counts=np.bincount(row[row>=0],weights=abs(coeff[row>=0])**2,minlength=len(reps))
        assert np.max(abs(counts-1))<1.e-12
        b=dict(reps=reps,row=row,coefficient=coeff,dim=len(reps),k=k,
               parity=parity,kindex=kindex)
        self._basis[key]=b
        return b

    def expand(self,v,b):
        out=np.zeros(self.dim,complex);ok=b['row']>=0
        out[ok]=b['coefficient'][ok]*v[b['row'][ok]]
        return out

    def project(self,v,b):
        one=v.ndim==1
        if one:v=v[:,None]
        out=np.zeros((b['dim'],v.shape[1]),complex);ok=b['row']>=0
        for j in range(v.shape[1]):
            np.add.at(out[:,j],b['row'][ok],b['coefficient'][ok].conj()*v[ok,j])
        return out[:,0] if one else out

    def components(self,b):
        reps=b['reps'];digits=self.digits[reps];m=1.-digits
        da=-np.sum(m*m,axis=1);dh=-np.sum(m,axis=1)
        dj=np.zeros(len(reps));rows=[];cols=[];jdata=[];fdata=[]
        for i,j,phi in self.pairs:
            dj-=m[:,i]*m[:,j]
            for si,sj,ccoef,fcoef in [(1,-1,-1.,-.5),(-1,1,-1.,-.5),
                   (1,1,0.,-.5*np.exp(2j*phi)),(-1,-1,0.,-.5*np.exp(-2j*phi))]:
                good=((digits[:,i]<2) if si==1 else (digits[:,i]>0))&((digits[:,j]<2) if sj==1 else (digits[:,j]>0))
                c=np.flatnonzero(good)
                target=reps[c]+si*self.powers[i]+sj*self.powers[j]
                row=b['row'][target];keep=row>=0
                c=c[keep];target=target[keep];row=row[keep]
                factor=np.sqrt(self.period[reps[c]]/self.period[target])*np.exp(-1j*b['k']*self.shift[target])
                rows.append(row);cols.append(c);jdata.append(ccoef*factor);fdata.append(fcoef*factor)
        row=np.concatenate(rows);col=np.concatenate(cols)
        J=sp.coo_matrix((np.concatenate(jdata),(row,col)),shape=(len(reps),len(reps))).tocsr()+sp.diags(dj)
        F=sp.coo_matrix((np.concatenate(fdata),(row,col)),shape=J.shape).tocsr()
        J.eliminate_zeros();F.eliminate_zeros()
        for a in [J,F]:
            err=a-a.getH();assert not err.nnz or abs(err.data).max()<2.e-12
        return dict(J=J,F=F,A=da,h=dh)

    @staticmethod
    def hamiltonian(components,F,A,h=.1):
        return components['J']+F*components['F']+sp.diags(A*components['A']+h*components['h'])

    def sources(self,ground,bg,be):
        g=self.expand(ground,bg);src=[];fullnorm=[];leak=[]
        for site in range(3):
            for sign in [-1,1]: # S+ lowers digit; S- raises digit.
                out=np.zeros(self.dim,complex)
                for t in range(self.nc):
                    i=3*t+site;good=(self.digits[:,i]>0) if sign==-1 else (self.digits[:,i]<2)
                    idx=self.states[good];target=idx+sign*self.powers[i]
                    out[target]+=np.sqrt(2/self.nc)*np.exp(1j*be['k']*t)*g[idx]
                reduced=self.project(out,be)
                norm=float(np.vdot(out,out).real);rem=max(0.,norm-float(np.vdot(reduced,reduced).real))
                src.append(reduced);fullnorm.append(norm);leak.append(rem)
        B=np.column_stack(src)
        assert max(leak)<1.e-10
        return B,dict(order=['A+','A-','B+','B-','C+','C-'],
                      complete_source_norm=fullnorm,momentum_projection_leak=leak)

    def ground_observables(self,v,b):
        g=self.expand(v,b);p=abs(g)**2;m=1.-self.digits
        z=p@m
        zz=np.array([p@(m[:,i]*m[:,j]) for i,j,phi in self.pairs])
        return dict(mean_Sz=float(z.mean()),Sz_by_sublattice=z.reshape(self.nc,3).mean(axis=0).tolist(),
                    minimum_site_Sz=float(z.min()),maximum_site_Sz=float(z.max()),
                    mean_nearest_neighbor_SzSz=float(zz.mean()),min_nearest_neighbor_SzSz=float(zz.min()),
                    fully_up_probability=float(p[0]),transverse_one_point='Exactly zero by spin-flip parity.')


def transition_rows(energies,W,Eg,source_norm,degeneracy=1.e-8):
    # Degenerate states are grouped into basis-independent spectral projectors.
    groups=[];lo=0
    for hi in range(1,len(energies)+1):
        if hi<len(energies) and energies[hi]-energies[lo]<degeneracy:continue
        amp=W[lo:hi].reshape(-1,3,2)
        wp=np.sum(abs(amp[:,:,0])**2,axis=0)
        wm=np.sum(abs(amp[:,:,1])**2,axis=0)
        intensity=(wp+wm)/2;total=float(intensity.sum())
        eta=(wm-wp)/np.maximum(wm+wp,1.e-300)
        fraction=intensity/max(total,1.e-300)
        source_fraction=np.sum(abs(W[lo:hi])**2,axis=0)/np.maximum(source_norm,1.e-300)
        groups.append(dict(first_index=lo,multiplicity=hi-lo,energy=float(np.mean(energies[lo:hi])-Eg),
                           intensity=total,intensity_by_site=intensity.tolist(),local_handedness=eta.tolist(),
                           local_intensity_fraction=fraction.tolist(),circular_weights_plus=wp.tolist(),
                           circular_weights_minus=wm.tolist(),fraction_of_complete_source=source_fraction.tolist(),
                           fraction_of_all_transverse_source=float(total/(np.sum(source_norm)/2))))
        lo=hi
    return groups


def qualifying(rows,weight_floor=1.e-8):
    ans=[]
    for row in rows:
        c=np.array(row['local_handedness']);I=np.array(row['local_intensity_fraction'])
        active=np.array(row['intensity_by_site'])>weight_floor
        neg=(c<=-.5)&active;pos=(c>=.5)&active
        if neg.sum()==1 and pos.sum()==2 and row['fraction_of_all_transverse_source']>=1.e-5:
            ans.append(row)
    return sorted(ans,key=lambda r:r['fraction_of_all_transverse_source'],reverse=True)


def independent_tests():
    c=Cluster(1,(0,1));d=c.dim
    sp1=np.array([[0,np.sqrt(2),0],[0,0,np.sqrt(2)],[0,0,0]],complex)
    sx=(sp1+sp1.T.conj())/2;sy=(sp1-sp1.T.conj())/(2j);sz=np.diag([1.,0.,-1.])
    def operator(o,i):
        a=np.array([[1.]])
        for s in range(c.n-1,-1,-1):a=np.kron(a,o if s==i else np.eye(3))
        return a
    X=[operator(sx,i) for i in range(c.n)];Y=[operator(sy,i) for i in range(c.n)];Z=[operator(sz,i) for i in range(c.n)]
    H=np.zeros((d,d),complex);F=.73;A=2.4;h=.1
    for i,j,phi in c.pairs:
        H-=X[i]@X[j]+Y[i]@Y[j]+Z[i]@Z[j]
        H-=F*(np.cos(phi)*X[i]+np.sin(phi)*Y[i])@(np.cos(phi)*X[j]+np.sin(phi)*Y[j])
    for i in range(c.n):H-=A*Z[i]@Z[i]+h*Z[i]
    errors=[]
    for parity in [0,1]:
        b=c.basis(0,parity);components=c.components(b)
        U=np.column_stack([c.expand(e,b) for e in np.eye(b['dim'])])
        errors.append(float(abs(U.conj().T@H@U-c.hamiltonian(components,F,A,h).toarray()).max()))
    assert max(errors)<1.e-12
    return dict(independent_cartesian_spin_operator_error=max(errors))


def full_nine():
    start=time.perf_counter();c=Cluster(3,(0,1));cases=[(0.,3.,'F0_control'),(1.,3.,'literal_A3'),
                     (1.,6.,'matched_classical_A3'),(3.,7.477747210701756,'matched_strong_F3')]
    components={}
    for parity in [0,1]:
        for k in range(c.nc):
            b=c.basis(k,parity);components[(k,parity)]=c.components(b)
    checks=independent_tests();results=[]
    for F,A,label in cases:
        sectors=[];ground=None
        for parity in [0,1]:
            for k in range(c.nc):
                b=c.basis(k,parity);H=c.hamiltonian(components[(k,parity)],F,A)
                en,v=eigsh(H,k=1,which='SA',tol=1.e-12,v0=np.random.default_rng(204+k+parity).normal(size=H.shape[0]))
                val=float(en[0]);res=float(np.linalg.norm(H@v[:,0]-val*v[:,0]))
                sectors.append(dict(kindex=k,parity=parity,dimension=b['dim'],ground_energy=val,residual=res))
                if ground is None or val<ground[0]:ground=(val,v[:,0],b)
        Eg,g,bg=ground
        assert bg['parity']==0 and bg['kindex']==0
        obs=c.ground_observables(g,bg)
        be=c.basis(1,1);H=c.hamiltonian(components[(1,1)],F,A)
        B,source=c.sources(g,bg,be)
        E,U=eigh(H.toarray(),driver='evd',check_finite=False,overwrite_a=True)
        W=U.conj().T@B
        norm=np.sum(abs(B)**2,axis=0)
        sumerr=float(np.max(abs(np.sum(abs(W)**2,axis=0)-norm)))
        moment=np.sum((E-Eg)[:,None]*abs(W)**2,axis=0)
        direct=np.sum(B.conj()*((H-Eg*sp.eye(H.shape[0]))@B),axis=0).real
        momenterr=float(np.max(abs(moment-direct)))
        rows=transition_rows(E,W,Eg,norm)
        qs=qualifying(rows)
        classical.A=A/2 # coherent-state S=1 / exact single-spin anisotropy shift
        classical.F=F;classical.h=.1
        ref=classical.mode_record([0.,-2*np.pi/3])
        reference=[{k:v for k,v in r.items() if k not in ['vector']} for r in ref]
        residual=np.linalg.norm(H@U[:,np.argmax(np.sum(abs(W)**2,axis=1))]-E[np.argmax(np.sum(abs(W)**2,axis=1))]*U[:,np.argmax(np.sum(abs(W)**2,axis=1))])
        out=dict(label=label,J=1.,F=F,A=A,h=.1,S=1,N=c.n,cells=c.nc,quotient_l=c.l.tolist(),
                 q_dot_a1_a2=[0.,2*np.pi/3],supercell_vectors_in_a1_a2=[[1,0],[0,3]],
                 ground_energy=Eg,ground_observables=obs,all_sector_ground_checks=sectors,
                 complete_excitation_sector_dimension=be['dim'],sources=source,
                 spectral_sum_rule_absolute_error=sumerr,spectral_first_moment_error=momenterr,
                 strongest_transition_residual=float(residual),
                 harmonic_reference_definition='Leading bilinear S=1 reference with exact single-ion one-flip gap A+h; use classical A/2.',
                 harmonic_reference=reference,qualifying_counterrotating_poles=qs,
                 strongest_poles=sorted(rows,key=lambda r:r['intensity'],reverse=True)[:18])
        assert sumerr<1.e-10 and momenterr<1.e-9
        if F==0:assert not qs
        np.savez_compressed(OUT/(label+'_N9_spectrum.npz'),energy=E-Eg,amplitudes=W,source_norm=norm,
                            ground_vector=g,ground_representatives=bg['reps'])
        (OUT/(label+'_N9.json')).write_text(json.dumps(out,indent=2)+'\n')
        print(label,'M=',obs['mean_Sz'],'qualifying',len(qs),'top',qs[:2],flush=True)
        results.append(out)
        del U
    result=dict(date='2026-12-04',definition=__doc__,independent_tests=checks,
                cases=results,runtime_seconds=time.perf_counter()-start,
                finite_cluster_scope='Three-cell 1x3 periodic quotient. Full 3^9 Hilbert space, exact parity and translation blocks. This torus is not C3 symmetric and does not establish the 2D quantum thermodynamic limit.')
    (OUT/'N9_complete_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('N9 COMPLETE seconds',result['runtime_seconds'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):full_nine()
