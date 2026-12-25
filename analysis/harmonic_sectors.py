"""Bare-boson sectors of the normal-ordered spin-1 harmonic middle mode.

Run with python -B harmonic_sectors.py. Uses only NumPy and compare.py.
This finite-torus control uses unrestricted harmonic bosons, including
unphysical occupation > 2 per site. No projection or refit is performed.
"""
import json
from pathlib import Path

import numpy as np
from compare import A, F, GEO, J, Q, S, bdg, h


def bogoliubov_modes(n):
    """Build a = U beta + V* beta^dagger in the site basis for the full torus."""
    nc, l1, l2, kq = GEO[n]
    assert n == 3 * nc
    onsite = 4*J*S + A*(2*S-1) + h
    U = np.zeros((n,n), dtype=complex)
    V = np.zeros_like(U)
    for k in range(nc):
        theta = 2*np.pi*k/nc
        q = theta * np.array([l1,l2])
        energies, d, _ = bdg(q, onsite)
        if k == kq:
            assert np.allclose(np.exp(1j*q), np.exp(1j*Q), rtol=0, atol=1e-12)
            energy = float(energies[1])
        plane = np.exp(1j*theta*np.arange(nc))/np.sqrt(nc)
        C = np.kron(plane[:, None], np.eye(3))
        cols = slice(3*k,3*k+3)
        # The lower Nambu block is a^dagger_{-q}, with the same site phase.
        U[:,cols] = C @ d[:,:,1].conj().T / np.sqrt(2*S)
        V[:,cols] = C @ d[:,:,0].conj().T / np.sqrt(2*S)
    return U, V, 3*kq+1, energy


def generating_function(Z, c, p0):
    """Independently extract coefficients of <psi|x^m|psi> by Fourier sampling.

    Each normalized harmonic single-quasiparticle state has the form
    sqrt(p0)*(c^T a^dagger)*exp(a^dagger Z a^dagger/2)|vac>.
    The analytic square root in each factor continues from x=0.
    """
    lambdas, basis = np.linalg.eigh(Z @ Z.conj().T)
    assert lambdas[-1] < 1
    weights = np.abs(basis.conj().T @ c)**2
    def G(x):
        den = 1. - x[...,None]**2*lambdas
        return p0*x*np.sum(weights/den,axis=-1)/np.prod(np.sqrt(den),axis=-1)
    # The radius suppresses aliasing of all probabilities above order 63.
    r = 0.5
    x = r*np.exp(2j*np.pi*np.arange(64)/64)
    coeff = np.fft.fft(G(x))/len(x)
    return coeff[1]/r, coeff[3]/r**3, G(np.array(1.))


def analyze(n):
    U, V, index, energy = bogoliubov_modes(n)
    I = np.eye(n)
    Z = np.linalg.solve(U.conj().T, V.conj().T)
    c = U[:,index] - Z @ V[:,index]
    K = Z @ Z.conj().T
    p0 = np.sqrt(np.linalg.det(I-K).real)
    p1 = p0 * np.vdot(c,c).real
    p3 = 0.5*p1*np.trace(K).real + p0*np.vdot(c,K @ c).real
    p1g, p3g, total = generating_function(Z,c,p0)

    # Direct Fock-space expansion of the symmetrized three-boson tensor.
    tensor = (c[:,None,None]*Z[None,:,:] + c[None,:,None]*Z[:,None,:]
              + c[None,None,:]*Z[:,:,None])
    fock3 = p0/6 * np.sum(abs(tensor)**2)
    i = np.arange(n)
    triple = p0/6 * np.sum(abs(tensor[i,i,i])**2)
    double = p0/2 * np.sum(abs(tensor[i,i,:])**2) - 3*triple
    errors = dict(
        metric=np.linalg.norm(U.conj().T @ U-V.conj().T @ V-I),
        canonical_pair=np.linalg.norm(U.T @ V-V.T @ U),
        symmetry_Z=np.linalg.norm(Z-Z.T),
        vacuum_normalization=abs(p0-1/abs(np.linalg.det(U))),
        creation_vector=np.linalg.norm(U.conj().T @ c-I[:,index]),
        quasiparticle_normalization=abs(total-1),
        generating_function_P1=abs(p1-p1g),
        generating_function_P3=abs(p3-p3g),
        direct_Fock_P3=abs(p3-fock3))
    assert max(errors.values()) < 1e-11, errors
    assert 0 <= triple <= p3 and 0 <= double <= p3-triple and p1+p3 <= 1.
    return dict(N=n, geometry=GEO[n], energy_J=energy, vacuum_P0=float(p0),
                P1=float(p1), P3=float(p3), P_ge5=float(1-p1-p3),
                P3_three_distinct_sites=float(p3-double-triple),
                P3_two_sites=float(double), P3_unphysical_triple_on_one_site=float(triple),
                errors={k:float(v) for k,v in errors.items()})


if __name__ == '__main__':
    report = dict(parameters=dict(S=S,J=J,F=F,A=A,h=h,q_dot_a=Q.tolist()),
                  description='Normal-ordered spin-1 harmonic middle mode, unrestricted bosons. '
                              'P3 components are absolute probabilities within the full state.',
                  records=[analyze(n) for n in sorted(GEO)])
    text = json.dumps(report,indent=2,allow_nan=False)+'\n'
    Path(__file__).with_suffix('.json').write_text(text,encoding='utf-8')
    print(text)
