"""Classical unit-spin kagome FM: local counterrotation in one Bloch mode.

H = -J sum_<ij> S_i.S_j - F sum_<ij> (e_ij.S_i)(e_ij.S_j)
    - A sum_i (S_i^z)^2 - h sum_i S_i^z.
e_ij is a unit vector along the physical, in-plane nearest-neighbor bond.
All exchange principal values are ferromagnetic for J,F > 0.
The model is an illustrative calculation, not a material parameter fit.
Time units set the positive gyromagnetic coefficient to one.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent
J, F, A, h = 1.0, 1.0, 3.0, 0.1
Q = np.array([np.pi / 3, 2 * np.pi / 3])
P = np.kron(np.eye(3), np.array([[0.0, -1.0], [1.0, 0.0]]))
# a1=(2,0), a2=(1,sqrt(3)); A=(0,0), B=(1,0), C=(1/2,sqrt(3)/2).
BONDS = [(0, 1, (0, 0), 0.0), (0, 1, (-1, 0), 0.0),
         (0, 2, (0, 0), np.pi / 3), (0, 2, (0, -1), np.pi / 3),
         (1, 2, (0, 0), 2 * np.pi / 3),
         (1, 2, (1, -1), 2 * np.pi / 3)]


def tensor(phi):
    e = np.array([np.cos(phi), np.sin(phi)])
    return J * np.eye(2) + F * np.outer(e, e)


def hessian(q):
    q = np.asarray(q)
    out = np.broadcast_to(np.eye(6) * (4 * J + 2 * A + h),
                          q.shape[:-1] + (6, 6)).astype(complex).copy()
    for a, b, offset, phi in BONDS:
        block = -np.exp(1j * np.einsum('...i,i->...', q, offset))[..., None, None] * tensor(phi)
        out[..., 2*a:2*a+2, 2*b:2*b+2] += block
        out[..., 2*b:2*b+2, 2*a:2*a+2] += block.conj().swapaxes(-1, -2)
    return out


def mode_record(q):
    H = hessian(q)
    D = -1j * P @ H
    energy, vectors = np.linalg.eig(D)
    rows = []
    for n in np.argsort(energy.real):
        if energy[n].real <= 0:
            continue
        v = vectors[:, n].reshape(3, 2)
        intensity = np.sum(abs(v)**2, axis=1)
        # delta S(t)=Re[v exp(+i omega t)]. Positive c is CCW viewed from +z.
        circulation = -2 * np.imag(v[:, 0].conj() * v[:, 1]) / intensity
        rows.append(dict(omega=float(energy[n].real),
                         imaginary_frequency=float(energy[n].imag),
                         local_circulation=circulation.tolist(),
                         local_transverse_fractions=(intensity / intensity.sum()).tolist(),
                         eigen_residual=float(np.linalg.norm(D @ vectors[:, n] - energy[n] * vectors[:, n])),
                         vector=v))
    return rows


def finite_lattice_check(v, omega, L=6):
    """Independent real-space Hessian and full nonlinear spin dynamics."""
    N = 3 * L * L
    idx = lambda x, y, s: 3 * ((x % L) * L + (y % L)) + s
    pairs, angles = [], []
    H = np.eye(2 * N) * (4 * J + 2 * A + h)
    w = np.empty((N, 2), dtype=complex)
    for x in range(L):
        for y in range(L):
            for s in range(3):
                w[idx(x, y, s)] = v[s] * np.exp(1j * (Q @ [x, y]))
            for a, b, (dx, dy), phi in BONDS:
                i, j = idx(x, y, a), idx(x + dx, y + dy, b)
                pairs.append((i, j)); angles.append(phi)
                T = tensor(phi)
                H[2*i:2*i+2, 2*j:2*j+2] -= T
                H[2*j:2*j+2, 2*i:2*i+2] -= T.T
    pairs = np.asarray(pairs)
    ev = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))])
    ii, jj = pairs.T
    bigP = np.kron(np.eye(N), np.array([[0., -1.], [1., 0.]]))
    realspace_error = np.linalg.norm((-1j * bigP @ H) @ w.ravel() - omega * w.ravel()) / np.linalg.norm(w)
    eps = 1.e-4
    xy = eps * w.real
    initial = np.column_stack([xy, np.sqrt(1 - np.sum(xy**2, axis=1))])

    def rhs(t, flat):
        spins = flat.reshape(N, 3)
        grad = np.zeros_like(spins)
        grad[:, 2] = -2 * A * spins[:, 2] - h
        gi = -J * spins[jj] - F * np.sum(ev * spins[jj], axis=1)[:, None] * ev
        gj = -J * spins[ii] - F * np.sum(ev * spins[ii], axis=1)[:, None] * ev
        np.add.at(grad, ii, gi); np.add.at(grad, jj, gj)
        return np.cross(spins, grad).ravel()

    period = 2 * np.pi / omega
    times = np.linspace(0, 2 * period, 1025)
    sol = solve_ivp(rhs, (0, times[-1]), initial.ravel(), method='DOP853',
                    t_eval=times, rtol=2.e-11, atol=1.e-13)
    assert sol.success, sol.message
    spins = sol.y.T.reshape(-1, N, 3)
    predicted = eps * np.real(np.exp(1j * omega * times[:, None, None]) * w[None, :, :])
    nonlinear_error = np.max(abs(spins[:, :, :2] - predicted)) / eps
    rates = np.stack([rhs(t, z).reshape(N, 3) for t, z in zip(times, sol.y.T)])
    area = spins[:, :, 0] * rates[:, :, 1] - spins[:, :, 1] * rates[:, :, 0]
    power = spins[:, :, 0]**2 + spins[:, :, 1]**2
    circulation = np.trapezoid(area, times, axis=0) / (omega * np.trapezoid(power, times, axis=0))
    return dict(L=L, sites=N, minimum_realspace_stiffness=float(np.linalg.eigvalsh(H).min()),
                Bloch_realspace_mode_residual=float(realspace_error),
                nonlinear_initial_amplitude=eps, nonlinear_periods=2,
                nonlinear_vs_linear_max_error_over_epsilon=float(nonlinear_error),
                nonlinear_circulation_mean_by_sublattice=circulation.reshape(-1, 3).mean(axis=0).tolist(),
                maximum_spin_length_error=float(np.max(abs(np.linalg.norm(spins, axis=2) - 1))))


def main():
    rows = mode_record(Q)
    selected = rows[1]
    assert min(selected['local_circulation']) < -.5
    assert max(selected['local_circulation']) > .5
    # Each site has four neighbors and ||J I+F e e^T||=J+F.
    # Block Gershgorin gives this positive bound at every wave vector.
    bound = 4*J + 2*A + h - 4*(J + F)
    assert bound > 0
    q = np.linspace(-np.pi, np.pi, 121)
    q1, q2 = np.meshgrid(q, q, indexing='ij')
    sample_min = np.linalg.eigvalsh(hessian(np.stack([q1, q2], axis=-1))).min()
    check = finite_lattice_check(selected['vector'], selected['omega'])
    assert check['Bloch_realspace_mode_residual'] < 1.e-10
    assert check['nonlinear_vs_linear_max_error_over_epsilon'] < 1.e-5
    assert np.max(abs(np.asarray(check['nonlinear_circulation_mean_by_sublattice']) -
                      selected['local_circulation'])) < 1.e-5
    for row in rows:
        v = row.pop('vector')
        row['vector_real'] = v.real.tolist()
        row['vector_imag'] = v.imag.tolist()
    out = dict(model=__doc__, parameters=dict(J=J, F=F, A=A, h=h),
               static_state='All classical unit spins along +z; z is perpendicular to the layer.',
               exchange_principal_values=[-J-F, -J, -J],
               q_dot_a1_a2=Q.tolist(), all_q_Hessian_lower_bound=bound,
               sampled_BZ_grid=[121,121], sampled_minimum_stiffness=float(sample_min),
               global_classical_ground_state_reason=(
                   'E-E_FM >= E_transverse_quadratic + (J/2) sum_<ij> (z_i-z_j)^2. '
                   'The field remainder is (h/2) sum_i (1-z_i)^2 >= 0. '
                   'The strictly positive all-q quadratic lower bound proves the +z FM minimum.'),
               positive_modes_at_selected_q=rows, selected_mode_index=1,
               high_symmetry_local_circulations={
                   'Gamma':[r['local_circulation'] for r in mode_record([0.,0.])],
                   'K':[r['local_circulation'] for r in mode_record([2*np.pi/3,-2*np.pi/3])]},
               independent_checks=check,
               scope='Constructive harmonic and nonlinear classical model check. No claim of experimental realization or novelty relative to all prior literature.',
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'result.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['parameters','all_q_Hessian_lower_bound',
          'positive_modes_at_selected_q','independent_checks']}, indent=2))


if __name__ == '__main__':
    main()
