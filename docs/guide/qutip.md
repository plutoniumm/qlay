# Coming from QuTiP

| QuTiP | qlay |
| --- | --- |
| `destroy(N)` | `q.mode().a`, size found for you |
| `tensor(a, b)` | `a * b` |
| `mesolve(H, psi, t, c_ops, e_ops)` | `q.run(H, t, start=psi, noise=..)`, then `r.mean(op)` |
| `steadystate` | `q.steady` |
| `H.eigenenergies()` | `q.eig(H)` |
| `basis(2, 0)` is excited | `A.ket(1)` is excited |
| `sigmaz`: +1 excited | `A.z`: +1 ground |
| `c_ops=[sqrt(k) a]` | `c.loss(k)` |

Bring an old object across with `q.from_qutip(obj, *parts)`. A state is always `V` with `rho = V V†`, a seed is fixed, and impossible inputs are rejected.

## What differs on purpose

| | QuTiP | qlay |
| --- | --- | --- |
| Level 0 of a qubit | often the excited one | the ground state. `n` is 1 when excited |
| An old `w / 2 * sigmaz()` | level 0 is on top | `w * A.n`, or `-w / 2 * A.z` |
| The array of `sigmap()` | lifts | is `A.a`, which lowers. `from_qutip` keeps arrays as they are |
| `fidelity` | the root | the chance itself, its square |
| `hilbert_dist` | the square | the distance itself |
| Entropy | in nats | in bits. `base=np.e` gives nats |
| Order of a superoperator | columns | rows. See `turn` on the page [Noise as a map](channel.md#from-qutip) |
| Y in `to_chi`, `to_superpauli` | turned over | as `A.y`: a minus sign for each Y |
| `brmesolve` | leaves out the shift of the energies by the bath | has it |
| `fmmesolve` | its spectrum leaves out 2 pi. Equal hops fade apart | `2 * np.pi * J(w)`. Equal hops act together, so a superposition fades at its true rate |
| `m` in PIQS | +N/2 is all excited | +N/2 is all in the ground state |
| A run with a bath's memory | you pick depth and exponents | found to `tol` |

## Every name

`A` `B` `C` are qubits, `c` `d` modes, `D` a qudit with 4 levels, `S` a spin 3/2, `f` `g` fermions. `H` is an energy, `t` times, `k` a rate,
`th` an angle, `x` places, `L` an equation as an array, as from `channel.liouvillian`. `psi` is a state of `A`, `s` and `u` states of `A` and `B`, `r` a result of `q.run` with `A` and `c`, `U` a gate.
`np` is NumPy, `I = np.eye(4)`. The rest is `from qlay import bath, channel, control, floquet, info, optics, plot, spins`.

### Operators

| QuTiP | qlay |
| --- | --- |
| `destroy` `create` `num` | `c.a` `c.a.dag` `c.n` |
| `position` `momentum` | `c.x` `c.p` |
| `displace` `squeeze` | `c.D(1 + 0.5j)` `c.S(0.4)` |
| `squeezing` | `q.exp(0.2 * (c.a * d.a - c.a.dag * d.a.dag))` |
| `sigmax` `sigmay` `sigmaz` | `A.x` `A.y` `A.z` |
| `sigmam` `sigmap` | `A.a` takes the energy out, `A.a.dag` puts it in |
| `spin_Jx` `spin_Jy` `spin_Jz` `spin_Jp` `spin_Jm` | `S.jx` `S.jy` `S.jz` `S.jp` `S.jm` |
| `jmat` `spin_J_set` | `S.jx, S.jy, S.jz` |
| `fdestroy` `fcreate` | `f.a` `f.a.dag`. The signs come by themselves |
| `charge` | `q.transmon(20, 0.25).charge` |
| `qeye` `identity` `qeye_like` | `1` in a sum, as `c.n + 1`, or `q.op(I, D)` |
| `qzero` `qzero_like` | `0` |
| `commutator` | `A.x * A.y - A.y * A.x` |
| `Qobj` | `q.op([[0, 2], [1, 0]], A)`, or `q.state([1, 0], A)` |
| `qdiags` | `q.op(np.diag([1, 2, 3], 1), D)` |
| `tunneling` | `q.op(np.eye(4, k=1) + np.eye(4, k=-1), D)` |
| `projection` `qutrit_ops` | `q.op(np.outer(I[0], I[1]), D)` |
| `phase` `phase_basis` | `q.qft(D) * (np.pi / 2 * D.n) * q.qft(D).dag` `q.qft(D) * D.ket(1)` |
| `direct_sum` `direct_sum_sparse` | `q.op(np.block([[I[:2, :2], I[:2, 2:]], [I[2:, :2], 3 * I[2:, 2:]]]), D)` |
| `direct_component` `set_direct_component` | `D.n.matrix()[2:, 2:]`. Change the array, then `q.op` |

### Time

| QuTiP | qlay |
| --- | --- |
| `QobjEvo` | `0.5 * A.z + q.cos(3 * q.t) * A.x` |
| `coefficient` `Coefficient` | `q.sin(q.t)` `q.gauss(1, 0.2)` `q.step(1)`, or measured points: `q.data(t, np.exp(-t))` |

### Parts together

| QuTiP | qlay |
| --- | --- |
| `tensor` `composite` | `A.ket(0) * B.ket(1)` `A.z * B.x` |
| `expand_operator` `local_matmul` | nothing to do: `A.x * s` leaves `B` alone |
| `ptrace` `tensor_contract` | `s.part(A)` |
| `tensor_swap` | `s.part(B, A)` |
| `subsystem_apply` | `channel.random(A) * s` |
| `einsum` | `np.einsum("abcb->ac", s.rho.reshape(2, 2, 2, 2))` |
| `enr_destroy` `enr_fock` `enr_thermal_dm` | `a.a` `a.ket(1) * b.ket(2)` `a.thermal(0.01) * b.thermal(0.01)`, with `a, b = q.modes(2, 5)` |
| `enr_tensor` `enr_ptrace` `enr_identity` | `A.ket(1) * a.ket(1)` `(a.ket(1) * b.ket(2)).part(a)` `a.n + 1` |
| `enr_nstates` `enr_state_dictionaries` | `len(a.ket(0).v)`. The order of the levels is not QuTiP's: ask `a.ket(1).mean(a.n)` |

### States

| QuTiP | qlay |
| --- | --- |
| `basis` `fock` `fock_dm` | `c.ket(2)` |
| `coherent` `coherent_dm` | `c.coherent(1 + 0.5j)` |
| `thermal_dm` | `c.thermal(0.4)`, or `c.thermal(T=20 * q.mK, w=5 * q.GHz)` |
| `maximally_mixed_dm` | `q.state(I / 4, D)` |
| `ket2dm` `bra` | `psi.rho` `psi.v.conj().T` |
| `ket` `qstate` `state_number_qobj` | `A.ket(0) * B.ket(1)` |
| `qutrit_basis` | `[D.ket(i) for i in range(3)]` |
| `spin_state` `spin_coherent` | `S.ket(1)`, with m = j - 1. `S.coherent(0.7, 0.4)` |
| `state_number_enumerate` | `np.ndindex(2, 3)` |
| `state_number_index` `state_index_number` | `np.ravel_multi_index([1, 1], [2, 3])` `np.unravel_index(4, [2, 3])` |
| `bell_state` | `q.cx(A, B) * A.h * (A.ket(0) * B.ket(0))` |
| `ghz_state` | `q.cx(A, C) * q.cx(A, B) * A.h * (A.ket(0) * B.ket(0) * C.ket(0))` |
| `w_state` `triplet_states` | `A.ket(1) * B.ket(0) + A.ket(0) * B.ket(1)` |
| `singlet_state` | `A.ket(0) * B.ket(1) - A.ket(1) * B.ket(0)` |
| `rand_ket` `rand_dm` | `info.random(A, B)` `info.random(A, B, rank=4)` |
| `rand_herm` `rand_unitary` | `info.random(A, kind="hermitian")` `info.random(A, kind="unitary")` |
| `rand_stochastic` | `abs(info.random(A, kind="unitary").matrix()) ** 2` |

### Gates

| QuTiP | qlay |
| --- | --- |
| `rx` `ry` `rz` | `A.rx(th)` `A.ry(th)` `A.rz(th)` |
| `snot` `s_gate` `t_gate` | `A.h` `A.s` `A.t` |
| `hadamard_transform` | `A.h * B.h` |
| `phasegate` `globalphase` | `A.p(th)` `np.exp(1j * th) * A.h` |
| `sqrtnot` `qrot` | `A.h * A.s * A.h` `A.rz(0.4) * A.rx(th) * A.rz(-0.4)` |
| `cnot` `cy_gate` `cz_gate` `csign` | `q.cx(A, B)` `q.cy(A, B)` `q.cz(A, B)` |
| `cphase` `cs_gate` `ct_gate` | `q.cp(A, B, th)`, with `np.pi / 2` and `np.pi / 4` |
| `swap` `sqrtswap` `swapalpha` | `q.swap(A, B)` `q.swap(A, B, 0.5)` |
| `iswap` `sqrtiswap` | `q.iswap(A, B)` `q.iswap(A, B, 0.5)` |
| `toffoli` `fredkin` `qft` | `q.ccx(A, B, C)` `q.cswap(A, B, C)` `q.qft(A, B)` |
| `molmer_sorensen` | `q.exp(-0.5j * th * A.x * B.x)` |
| `berkeley` | `q.exp(1j * np.pi / 8 * (2 * A.x * B.x + A.y * B.y))` |
| `qubit_clifford_group` | `channel.cliffords(A)` |

### Running

| QuTiP | qlay |
| --- | --- |
| `sesolve` `mesolve` `krylovsolve` | `q.run(H, t, start=psi, noise=A.loss(k))` |
| `mesolve` with your own superoperator | `channel.lindblad(L, A)` takes `L` apart into an energy and noise for `q.run`. `L` goes by rows, see `turn` on the page [Noise as a map](channel.md#from-qutip) |
| `mcsolve` `McResult` `MultiTrajResult` | `q.run(H, t, psi, A.loss(k), method="jump", shots=50)`, then `r.sem(A.z)` for the random error |
| `target_tol` of `mcsolve` | `q.run(H, t, psi, A.loss(k), method="jump", track=A.z, sem=0.05)` goes on until the random error is below 0.05. `shots=` is then the most |
| `expect` `variance` | `r.mean(c.n)` `r.var(c.n)` |
| `steadystate` | `q.steady(H, A.loss(k))` |
| `pseudo_inverse` | `np.linalg.pinv(channel.liouvillian(H, A.loss(k)))`, with the steady state taken out on both sides |
| `simdiag` | `q.eig(A.z * B.z + 0.1 * A.x * B.x, states=True)`: one sum of them all, then the mean of each |
| `propagator` `Propagator` | `q.propagator(H, 1)` `q.propagator(H, 1, noise=A.loss(k))`. For many times `q.propagator(H, [0, 1, 2])`: a list, one for each |
| `propagator_steadystate` | `q.propagator(H, 1, noise=A.loss(k)) ** 1000 * psi` |
| `qsave` `qload` | `r.save("r.npz")` `q.load("r.npz")` |
| `n_thermal` | `c.thermal(T=20 * q.mK, w=5 * q.GHz).mean(c.n)` |
| `convert_unit` | `1 * q.meV / q.GHz`, also with `q.eV` `q.J`. Mostly not needed: `5 * q.GHz` goes with `T=20 * q.mK` |

### Pictures

| QuTiP | qlay |
| --- | --- |
| `wigner` `qfunc` `QFunc` | `r.wigner(c)` `r.husimi(c)` |
| `spin_wigner` `spin_q_function` | `psi.wigner(A, [0, 1], [0, 2])` `psi.husimi(A, [0, 1], [0, 2])` |
| `wigner_transform` of many spins | `s.mean((1 + 3**0.5 * A.z) * (1 + 3**0.5 * B.z) / 4)`, with both turned to each angle |
| `HarmonicOscillatorProbabilityFunction` `Distribution` | `r.wigner(c).sum(0) * 0.1` |
| `HarmonicOscillatorWaveFunction` `psi_fock_multiple_position_complex` | `c.coherent(1).wave(c, x)` `c.ket(3).wave(c, x)` |
| `TwoModeQuadratureCorrelation` | `abs((c.ket(1) * d.coherent(1)).wave((c, d), (x, x))) ** 2`. For other angles turn the modes first, with `q.exp(-1j * th * c.n)` |
| `plot_wigner` `plot_qfunc` `wigner_cmap` | `plot.wigner(r, c)` `plot.husimi(r, c)` |
| `plot_fock_distribution` | `plot.bars(r, c)` |
| `plot_wigner_sphere` `plot_spin_distribution` | `plot.sphere(psi)` `plot.sphere(psi, kind="husimi")` |
| `sphereplot` | `plot.sphere(psi.wigner(A))`, or any array (phi, theta) of yours |
| `Bloch` | `plot.bloch(psi)` |
| `hinton` | `plot.matrix(s)` |
| `matrix_histogram` `complex_phase_cmap` | `plot.matrix(s, phase=True)`: the height is the size, the colour the phase |
| `plot_qubism` `anim_qubism` | `plot.qubism(A.ket(0) * B.ket(1))` `q.run(A.x * B.x, [0, 1]).movie(plot.qubism)` |
| `plot_schmidt` | `plot.schmidt(q.cx(A, B) * A.h * (A.ket(0) * B.ket(0)), A)` |
| `plot_energy_levels` `plot_expectation_values` | `plot.levels(H)` `r.plot(A.n, c.n)` |
| `anim_wigner` `anim_wigner_sphere` `anim_sphereplot` | `r.movie(c)` `r.movie(A)` |
| `anim_qfunc` `anim_fock_distribution` `anim_spin_distribution` | `r.movie(c, plot.husimi)` `r.movie(c, plot.bars)` `r.movie(A, plot.sphere)` |
| `anim_hinton` `anim_matrix_histogram` `anim_schmidt` | `r.movie(plot.matrix)` `q.run(A.x * B.x, [0, 1]).movie(A, plot.schmidt)` |

### Numbers about states

| QuTiP | qlay |
| --- | --- |
| `fidelity` | `info.fidelity(s, u) ** 0.5` |
| `tracedist` `bures_dist` `bures_angle` `hellinger_dist` | `info.distance(s, u)`, with `kind=` `"bures"` `"angle"` `"hellinger"` |
| `hilbert_dist` | `info.distance(s, u, "hilbert") ** 2` |
| `entropy_vn` `entropy_linear` | `info.entropy(s, base=np.e)` `info.entropy(s, kind="linear")` |
| `entropy_mutual` `entropy_conditional` | `info.mutual(s, A, B, np.e)` `info.conditional(s, A, B, np.e)` |
| `entropy_relative` | `info.relative(s, u, np.e)` |
| `concurrence` `negativity` `partial_transpose` | `info.concurrence(s)` `info.negativity(s, A)` `info.transpose(s, A)` |
| `logarithmic_negativity` | `info.negativity(info.covariance(c.ket(0) * d.ket(0)), 0, log=True) * np.log(2)` |
| `covariance_matrix` `wigner_covariance_matrix` | `info.covariance(r.last, c.x, c.p)` `info.covariance(r.last)` |
| `correlation_matrix` `correlation_matrix_quadrature` | `[[r.last.mean(j * i) for j in (c.x, c.p)] for i in (c.x, c.p)]` |
| `correlation_matrix_field` | the same with `c.a, c.a.dag` |
| `entangling_power` | `info.power(q.cx(A, B))` |

### Measuring

`seen = A.count(k)` is a detector, `rec` a measured record: an array (runs, detectors, times - 1).

| QuTiP | qlay |
| --- | --- |
| `measure` `measure_observable` | `psi.measure(A.x, shots=1)`. The state after it is `(1 + A.x) * psi` for +1 |
| `measurement_statistics` `measurement_statistics_observable` | `[info.fidelity(psi, v) for v in q.eig(A.x, states=True)[1]]` |
| `measure_povm` `measurement_statistics_povm` | `psi.measure(povm=[0.8 * A.n, 1 - 0.8 * A.n])` `psi.mean(0.8 * A.n)` |
| `ssesolve` `smesolve` | `q.run(H, t, psi, detect=A.homodyne(k), track=A.z, shots=50)`. With `noise=` or `eff=0.5` the state is mixed |
| `StochasticResult` `StochasticTrajResult` | `.record` is the signal, `.runs(A.z)` the mean in each run |
| `countstat_current` `countstat_current_noise` | `optics.counts(H, A.loss(k), A.loss(k))` |
| `col_times` `col_which` of `mcsolve` | `q.run(H, t, psi, detect=seen, shots=50).clicks`, or with `noise=` and `method="jump"`: for each run a list of (time, which) |
| `run_from_experiment` | `q.run(H, t, psi, detect=A.homodyne(k), record=rec)` |

### Feedback

| QuTiP | qlay |
| --- | --- |
| `ExpectFeedback` | `q.run(q.mean(A.z) * A.x, t, psi)` |
| `StateFeedback` | `q.mean(q.op(np.diag([0, 1]), A))`: each entry of the state is the mean of an operator |
| `CollapseFeedback` | `q.run((1 - B.n) * A.x + np.pi / 2 * seen.signal * B.x, t, psi, detect=seen)`: the click turns a helper `B`, and that stops the drive |
| `WienerFeedback` | left out: a detector shows the signal, never the bare noise. `seen.signal` is the signal |

### Maps

`m = q.propagator(H, 1, noise=A.loss(k))`. `h = H.matrix()`. For the order of rows see [Noise as a map](channel.md#from-qutip).

| QuTiP | qlay |
| --- | --- |
| `to_super` `to_choi` `to_kraus` `to_stinespring` | `m.super` `m.choi` `m.kraus` `m.stinespring` |
| `to_chi` `qpt` | `4 * m.chi`, a 4 for each qubit, `m.chi.T` |
| `to_superpauli` `superpauli_to_super` | `m.pauli` `channel.pauli(m.pauli, A).super` |
| `kraus_to_super` `kraus_to_choi` | `channel.kraus(m.kraus, A).super` `channel.kraus(m.kraus, A).choi` |
| `liouvillian` `lindblad_dissipator` | `channel.liouvillian(H, A.loss(k))` `channel.liouvillian(0, A.loss(k))` |
| `operator_to_vector` `vector_to_operator` | `psi.rho.ravel()` `psi.rho.ravel().reshape(2, 2)` |
| `spre` `spost` `sprepost` | `np.kron(h, np.eye(2))` `np.kron(np.eye(2), h.T)` `np.kron(h, h.T)` |
| `scommutator` `santicommutator` | `np.kron(h, np.eye(2)) - np.kron(np.eye(2), h.T)`, or with a plus |
| `super_tensor` | `m * channel.random(B)` |
| `to_tensor_rep` `from_tensor_rep` | `m.super.reshape(2, 2, 2, 2)`, and back |
| `average_gate_fidelity` `process_fidelity` | `channel.fidelity(m, A.x)` `channel.process(m, A.x)` |
| `unitarity` `dnorm` | `channel.unitarity(m)` `channel.distance(m, A.x)` |
| `rand_super` `rand_super_bcsz` `rand_kraus_map` | `channel.random(A)` `channel.random(A, rank=2)` |
| `qpt_plot` `qpt_plot_combined` | `plot.matrix(m.chi)` |

### Light

| QuTiP | qlay |
| --- | --- |
| `correlation_2op_1t` | `optics.corr(c.n, t, c.a.dag, right=c.a, noise=c.loss(1, thermal=0.2))` |
| `correlation_2op_2t` | `optics.corr(c.n, t, c.a.dag, right=c.a, noise=c.loss(1), start=c.ket(1), wait=[0, 1])` |
| `correlation_3op` `correlation_3op_1t` `correlation_3op_2t` | `optics.corr(c.n, t, c.n, left=c.a.dag, right=c.a, noise=c.loss(1, thermal=0.2))` |
| `coherence_function_g1` `coherence_function_g2` | `optics.g1(c.n, t, c.a, c.loss(1, thermal=0.2))` `optics.g2(c.n, t, c.a, c.loss(1, thermal=0.2))` |
| `spectrum` | `optics.spectrum(c.n, [0, 1, 2], c.a, c.loss(1, thermal=0.2))` |
| a `HEOMSolver` in any of these | `env=`, as in `optics.corr(H, t, A.a.dag, right=A.a, noise=A.loss(k), env=on)` |
| `spectrum_correlation_fft` | `2 * np.trapezoid(np.exp(-1j * np.outer([0, 1], t)) * np.exp(-t), t).real` |
| `scattering_probability` `temporal_scattered_state` | `optics.scatter(H, t, psi, A.loss(1), noise=[])`, added up, is the chance. `noise=None` gives the amplitude, when all ends in the ground state |
| `temporal_basis_vector` | `np.eye(5)[3]`: one photon in time slot 3 |

### Baths

`e = bath.drude(0.1, 1, T=0.5)` is a bath, `on = e.on(A.x)` a bath felt through `A.x`, `lead = bath.lorentz(0.3, 0, 5, T=0.4, mu=0.5)` one of fermions.

| QuTiP | qlay |
| --- | --- |
| `heomsolve` `HEOMResult` | `bath.run(H, t, psi, on)`. `start=r` carries on with all that the bath remembers |
| `HierarchyADOs` `HierarchyADOsState` | `bath.run(H, t, psi, on, keep=True).memory` `bath.run(H, t, psi, on, keep=True).terms` |
| `steady_state` of a `HEOMSolver` | `bath.steady(H, on)` |
| `brmesolve` `ulmesolve` | `bath.run(H, t, psi, on, method="redfield")` `bath.run(H, t, psi, on, method="lindblad")` |
| `bloch_redfield_tensor` `brterm` | `bath.table(H, on)`, less `channel.liouvillian(H)` for the bath alone |
| `brcrossterm` | `bath.table(H, e.on(A.x + A.y)) - bath.table(H, e.on(A.x)) - bath.table(H, e.on(A.y))`, plus `channel.liouvillian(H)` |
| `UL_transform` | `bath.jumps(H, on)` `bath.shift(H, on)` |
| `nm_mcsolve` `NmmcResult` | `bath.run(0.5 * A.z, t, psi, noise=A.dephase(q.sin(q.t)))`: exact, not random |
| `DrudeLorentzEnvironment` `DrudeLorentzBath` `DrudeLorentzPadeBath` | `bath.drude(0.1, 1, T=0.5)` |
| `UnderDampedEnvironment` `UnderDampedBath` | `bath.under(0.1, 1, 0.2, T=0.5)`, where k is `lam**2 / (2 * w0**2)` |
| `OhmicEnvironment` | `bath.ohmic(0.1, 3, s=1, T=0.5)` |
| `LorentzianEnvironment` `LorentzianBath` `LorentzianPadeBath` | `bath.lorentz(0.3, 0, 5, T=0.4, mu=0.5)` |
| `BosonicEnvironment` `FermionicEnvironment` | `bath.custom(t, t * np.exp(-t), T=0.5)`, with `mu=` for fermions. `e.density(1)` `e.spectrum(1)` `e.corr(1)` |
| `ExponentialBosonicEnvironment` `ExponentialFermionicEnvironment` | `bath.exps([0.1], [1])` `bath.exps([0.1], [1], hole=([0.2], [1]))` |
| `Bath` `BosonicBath` `FermionicBath` | `e.on(A.x)` `lead.on(f.a)` |
| `CFExponent` `BathExponent` | `e.fit(4).terms` |
| `aaa` `prony_methods` `espira1` `espira2` | `e.fit(4)`, or for your own points `bath.custom(t=t, corr=np.exp(-t)).terms` |
| `iterated_fit` | `control.fit(lambda t, a, b: a * np.exp(-b * t), t, np.exp(-t), guess=[0.5, 0.5])` |
| `system_terminator` | `channel.liouvillian(0, q.jump(A.x, 2 * k))`. `bath.run` needs none |
| `ttmsolve` | `bath.memory(short, 40)`, with `short` four short runs |

### Drives that repeat

`W = 0.5 * A.z + 1.5 * q.cos(2 * q.t) * A.x` repeats every `T = np.pi`.

| QuTiP | qlay |
| --- | --- |
| `FloquetBasis` | `floquet.modes(W, T).e` `floquet.modes(W, T).at(0.5)` |
| `fsesolve` `dysolve` `Dysolve` | `floquet.run(W, t, psi, T)` |
| `dysolve_propagator` | `q.propagator(W, 1)` |
| `fmmesolve` | `floquet.run(W, t, psi, T, env=on)`, and where it settles: `floquet.steady(W, T=T, env=on)` |
| `floquet_tensor` | `floquet.modes(W, T).rates(on)` |
| `steadystate_floquet` `steadystate_fourier` | `floquet.steady(W, A.loss(k), T).mean(A.z)[:-1].mean()` |

### Many identical spins

`G = spins.many(4)`, `rho = G.thermal(0.5).rho`, `one = rho / G.copies`, `at = G.j == 1`, `qubits` is a list of 4 qubits.

| QuTiP | qlay |
| --- | --- |
| `Dicke` | `q.run(G.jx, t, G.ket(4), G.loss(k) + G.loss(k, shared=True))` |
| `mcsolve` `smesolve` with a collective jump | `q.run(G.jx, t, G.ket(4), detect=G.count(k, shared=True), shots=50)` |
| `jspin` | `G.jx` `G.jy` `G.jz` `G.jp` `G.jm` |
| `excited` `ground` `superradiant` | `G.ket(4)` `G.ket(0)` `G.ket(2)` |
| `dicke` `ghz` `css` | `G.dicke(1, 0)` `G.ket(0) + G.ket(4)` `G.coherent(np.pi - th, 0.4)` |
| `dicke_basis` `jmm1_dictionary` | `q.state(rho, G)`, where row i is the level `G.j[0], G.m[0]` |
| `num_dicke_states` `num_dicke_ladders` `num_tls` | `G.dim` `len(set(G.j))` `G.N` |
| `j_min` `j_vals` | `G.j.min()` `sorted(set(G.j))` |
| `state_degeneracy` `energy_degeneracy` `m_degeneracy` | `G.copies[at][0]` `G.copies[G.m == 0].sum()` `(G.m == 0).sum()` |
| `get_blocks` `block_matrix` | `G.j[:, None] == G.j` |
| `dicke_blocks` `dicke_blocks_full` | `rho[at][:, at]` `one[at][:, at]` |
| `dicke_function_trace` | `sum(G.copies * one.diagonal() ** 2)`, for a `one` with no entries off the diagonal |
| `entropy_vn_dicke` `purity_dicke` | `spins.entropy(G.ket(2), np.e)` `spins.purity(G.ket(2))` |
| `Pim` `tau_column` `am` `ap` | `sum(abs(L.matrix()) ** 2 for L in G.loss(k))`: the rate from column to row |
| `isdiagonal` | `np.allclose(rho, np.diag(np.diag(rho)))` |
| `spin_algebra` `collapse_uncoupled` `identity_uncoupled` | `[a.x / 2 for a in qubits]` `[a.loss(k) for a in qubits]` `1` |
| `clebsch` | `spins.clebsch(0.5, 1, 1.5, 0.5, 0, 0.5)` |

### Not here

| QuTiP | Why, and what to use |
| --- | --- |
| `zero_ket` | no state has chance 0. As an array: `np.zeros(4)` |
| `SESolver` `MESolver` `MCSolver` `NonMarkovianMCSolver` `BRSolver` `ULMESolver` `FMESolver` `SMESolver` `SSESolver` `HEOMSolver` `Result` | the functions do it. Go on from a result with `q.run(H, t, start=r)` |
| `IntegratorScipyAdams` `IntegratorScipyBDF` `IntegratorScipylsoda` `IntegratorScipyDop853` `IntegratorTsit5` `IntegratorVern7` `IntegratorVern9` `IntegratorDiag` `IntegratorKrylov` `IntegratorException` | qlay picks the steps. You pick `tol=` |
| `RouchonSODE` `EulerSODE` `Milstein_SODE` `Taylor1_5_SODE` `Implicit_Milstein_SODE` `Implicit_Taylor1_5_SODE` `PlatenSODE` `Explicit1_5_SODE` `PredCorr_SODE` | the same, with `detect=` |
| `HSolverDL` | `bath.run` |
| `floquet_modes` `floquet_modes_t` `floquet_modes_table` `floquet_modes_t_lookup` `floquet_states` `floquet_states_t` `floquet_master_equation_rates` | old names for `floquet.modes`: `.e`, `.at(0.5)`, `.rates(on)` |
| `floquet_state_decomposition` `floquet_wavefunction` `floquet_wavefunction_t` | old names: `[np.vdot(m.v, psi.v) for m in floquet.modes(W, T).at(0)]` and `floquet.run` |
| `isket` `isbra` `isoper` `isherm` `issuper` `isoperket` `isoperbra` | a state, an operator and a map are types of their own, and what must be Hermitian is checked |
| `reshuffle` `stack_columns` `unstack_columns` `stacked_index` `unstacked_index` | NumPy's reshape and transpose, as turn does on the page [Noise as a map](channel.md#from-qutip) |
| `parallel_map` `serial_map` `loky_pmap` `mpi_pmap` | put a list in `H`: `q.run(q.sweep([0.1, 0.2]) * A.x, t)` runs it on all cores |
| `settings` `CoreOptions` `CompilationOptions` `clean_compiled_coefficient` | there is nothing to set |
| `about` `version_table` `cite` | `q.status()` shows the device |
| `file_data_read` `file_data_store` | `np.loadtxt` and `np.savetxt` |
| `complex_array_to_rgb` `MidpointNorm` | `plot.matrix(s, phase=True)` gives each phase its colour. matplotlib has TwoSlopeNorm |
