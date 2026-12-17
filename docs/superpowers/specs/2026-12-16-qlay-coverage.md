# QuTiP coverage

Every name QuTiP 5.4.0 exports or lists in its API pages (396 of them), and where it lives in qlay. 327 are covered and 69 are left out.
`tests/test_qutip.py` does each covered name here and compares its number with QuTiP's. [Coming from QuTiP](../../guide/qutip.md) has the line for each.

## Step 1: the core

- **operators on a part (`c.a`, `A.x`, `S.jz`)**: `create`, `destroy`, `num`, `position`, `momentum`, `phase`, `qeye`, `qeye_like`, `identity`, `qzero`, `qzero_like`, `qdiags`, `sigmam`, `sigmap`, `sigmax`, `sigmay`, `sigmaz`, `jmat`, `spin_J_set`, `spin_Jm`, `spin_Jp`, `spin_Jx`, `spin_Jy`, `spin_Jz`, `displace`, `squeeze`, `squeezing`, `commutator`, `qutrit_ops`, `fcreate`, `fdestroy`, `tunneling`, `Qobj`
- **time in a formula (`q.t`, `q.cos`, `q.gauss`, `q.data`)**: `QobjEvo`, `coefficient`, `Coefficient`
- **parts join by themselves; `r.part(c)` looks at one part**: `tensor`, `composite`, `expand_operator`, `tensor_swap`, `tensor_contract`, `ptrace`, `einsum`, `local_matmul`, `subsystem_apply`
- **states (`c.ket(3)`, `c.coherent(2)`, `c.thermal(0.1)`, `q.state`)**: `basis`, `bra`, `ket`, `ket2dm`, `fock`, `fock_dm`, `coherent`, `coherent_dm`, `thermal_dm`, `maximally_mixed_dm`, `projection`, `qstate`, `qutrit_basis`, `phase_basis`, `spin_coherent`, `spin_state`, `state_index_number`, `state_number_enumerate`, `state_number_index`, `state_number_qobj`
- **q.run**: `sesolve`, `mesolve`, `mcsolve`, `krylovsolve`, `McResult`, `MultiTrajResult`
- **`r.mean(x)`, `r.var(x)`**: `expect`, `variance`
- **q.steady**: `steadystate`, `steadystate_fourier`, `pseudo_inverse`
- **`q.eig` (energies and their states)**: `simdiag`, `plot_energy_levels`
- **q.propagator**: `propagator`, `Propagator`, `propagator_steadystate`
- **`r.save()`, `q.load()` (a safe format, not pickle)**: `qsave`, `qload`
- **`q.run(dim=...)`, a limit on total photons (step 2)**: `enr_destroy`, `enr_fock`, `enr_identity`, `enr_nstates`, `enr_ptrace`, `enr_state_dictionaries`, `enr_tensor`, `enr_thermal_dm`
- **units (`q.GHz`, `q.mK`, `q.meV`); `c.thermal(T=, w=)` takes a temperature**: `convert_unit`, `n_thermal`
- **`r.wigner(c)`, `s.wave(c, x)`**: `wigner`, `wigner_transform`, `qfunc`, `QFunc`, `spin_q_function`, `spin_wigner`, `Distribution`, `HarmonicOscillatorProbabilityFunction`, `HarmonicOscillatorWaveFunction`, `TwoModeQuadratureCorrelation`, `psi_fock_multiple_position_complex`
- **qlay.plot and `r.plot()`**: `Bloch`, `hinton`, `matrix_histogram`, `plot_expectation_values`, `plot_fock_distribution`, `plot_qfunc`, `plot_qubism`, `complex_phase_cmap`, `plot_schmidt`, `plot_spin_distribution`, `plot_wigner`, `plot_wigner_sphere`, `sphereplot`, `wigner_cmap`
- **`r.movie()`**: `anim_fock_distribution`, `anim_hinton`, `anim_matrix_histogram`, `anim_qfunc`, `anim_qubism`, `anim_schmidt`, `anim_sphereplot`, `anim_spin_distribution`, `anim_wigner`, `anim_wigner_sphere`

## Step 2: labs

- **joined states: made with gates. Random ones: `qlay.info`**: `bell_state`, `ghz_state`, `w_state`, `singlet_state`, `triplet_states`, `rand_dm`, `rand_herm`, `rand_ket`, `rand_unitary`, `rand_stochastic`
- **qlay.info**: `fidelity`, `tracedist`, `bures_angle`, `bures_dist`, `hellinger_dist`, `hilbert_dist`, `concurrence`, `negativity`, `entangling_power`, `entropy_conditional`, `entropy_linear`, `entropy_mutual`, `entropy_relative`, `entropy_vn`, `partial_transpose`, `logarithmic_negativity`, `covariance_matrix`, `correlation_matrix`, `correlation_matrix_field`, `correlation_matrix_quadrature`, `wigner_covariance_matrix`
- **qlay.channel (what noise does to a state, as a map)**: `kraus_to_choi`, `kraus_to_super`, `superpauli_to_super`, `to_chi`, `to_choi`, `to_kraus`, `to_stinespring`, `to_super`, `to_superpauli`, `lindblad_dissipator`, `liouvillian`, `operator_to_vector`, `vector_to_operator`, `spost`, `spre`, `sprepost`, `scommutator`, `santicommutator`, `super_tensor`, `average_gate_fidelity`, `process_fidelity`, `unitarity`, `dnorm`, `rand_kraus_map`, `rand_super`, `rand_super_bcsz`, `qpt`, `qpt_plot`, `qpt_plot_combined`, `to_tensor_rep`, `from_tensor_rep`
- **`measure()`, and `detect=` in `q.run`**: `measure`, `measure_observable`, `measure_povm`, `measurement_statistics`, `measurement_statistics_observable`, `measurement_statistics_povm`, `ssesolve`, `smesolve`, `StochasticResult`, `StochasticTrajResult`, `countstat_current`, `countstat_current_noise`
- **`q.transmon`**: `charge`
- **gates on parts (`A.h`, `q.cx`, `q.exp`)**: `qft`, `swap`, `rx`, `ry`, `rz`, `sqrtnot`, `snot`, `phasegate`, `qrot`, `cy_gate`, `cz_gate`, `s_gate`, `t_gate`, `cs_gate`, `ct_gate`, `cphase`, `cnot`, `csign`, `berkeley`, `swapalpha`, `iswap`, `sqrtswap`, `sqrtiswap`, `fredkin`, `molmer_sorensen`, `toffoli`, `hadamard_transform`, `qubit_clifford_group`, `globalphase`

## Step 3: the rest of QuTiP

- **qlay.bath**: `brmesolve`, `bloch_redfield_tensor`, `brterm`, `brcrossterm`, `ulmesolve`, `UL_transform`, `nm_mcsolve`, `NmmcResult`, `heomsolve`, `HEOMResult`, `HierarchyADOs`, `HierarchyADOsState`, `BosonicEnvironment`, `CFExponent`, `DrudeLorentzEnvironment`, `ExponentialBosonicEnvironment`, `ExponentialFermionicEnvironment`, `FermionicEnvironment`, `LorentzianEnvironment`, `OhmicEnvironment`, `UnderDampedEnvironment`, `system_terminator`, `Bath`, `BathExponent`, `BosonicBath`, `DrudeLorentzBath`, `DrudeLorentzPadeBath`, `FermionicBath`, `LorentzianBath`, `LorentzianPadeBath`, `UnderDampedBath`, `iterated_fit`, `aaa`, `prony_methods`, `espira1`, `espira2`, `ttmsolve`
- **qlay.floquet (systems that repeat in time)**: `fmmesolve`, `fsesolve`, `FloquetBasis`, `floquet_tensor`, `steadystate_floquet`, `dysolve`, `dysolve_propagator`, `Dysolve`
- **qlay.optics**: `coherence_function_g1`, `coherence_function_g2`, `correlation_2op_1t`, `correlation_2op_2t`, `correlation_3op`, `correlation_3op_1t`, `correlation_3op_2t`, `spectrum`, `spectrum_correlation_fft`, `scattering_probability`, `temporal_basis_vector`, `temporal_scattered_state`
- **qlay.spins (many identical spins; PIQS)**: `Dicke`, `Pim`, `am`, `ap`, `block_matrix`, `collapse_uncoupled`, `css`, `dicke`, `dicke_basis`, `dicke_blocks`, `dicke_blocks_full`, `dicke_function_trace`, `energy_degeneracy`, `entropy_vn_dicke`, `excited`, `ghz`, `ground`, `identity_uncoupled`, `isdiagonal`, `jspin`, `m_degeneracy`, `num_dicke_ladders`, `num_dicke_states`, `num_tls`, `purity_dicke`, `spin_algebra`, `state_degeneracy`, `superradiant`, `tau_column`, `clebsch`, `get_blocks`, `j_min`, `j_vals`, `jmm1_dictionary`
- **direct sums, with maths on formulas**: `direct_component`, `direct_sum`, `direct_sum_sparse`, `set_direct_component`

## Inside QuTiP's classes

Not among the 396 names, but things people use.

- **methods of QuTiP's classes**: `col_times`, `col_which`, `run_from_experiment`, `ExpectFeedback`, `StateFeedback`, `CollapseFeedback`, `steady_state`

Ways to call a name above:

- `propagator` for a list of times: `q.propagator(H, [0, 1, 2])`, a list of gates, or of maps with noise.
- `mesolve` with your own superoperator: `channel.lindblad(L, *parts)` takes it apart into `H` and noise for `q.run`.
- `mcsolve` with `target_tol`: `q.run(..., sem=0.01)` goes on until the random error is small enough.

Left out: `WienerFeedback`. A detector shows the signal (`d.signal`), never the bare noise.

## Left out

- **code plumbing: `qlay` does this itself**: `CompilationOptions`, `clean_compiled_coefficient`, `CoreOptions`, `settings`, `loky_pmap`, `mpi_pmap`, `parallel_map`, `serial_map`, `IntegratorException`, `reshuffle`, `stack_columns`, `stacked_index`, `unstack_columns`, `unstacked_index`, `isbra`, `isherm`, `isket`, `isoper`, `isoperbra`, `isoperket`, `issuper`
- **class copies of solver functions: `q.run(start=r)` carries on from a result**: `SESolver`, `MESolver`, `MCSolver`, `NonMarkovianMCSolver`, `BRSolver`, `ULMESolver`, `FMESolver`, `SMESolver`, `SSESolver`, `HEOMSolver`, `Result`
- **old names QuTiP itself has replaced**: `HSolverDL`, `floquet_master_equation_rates`, `floquet_modes`, `floquet_modes_t`, `floquet_modes_t_lookup`, `floquet_modes_table`, `floquet_state_decomposition`, `floquet_states`, `floquet_states_t`, `floquet_wavefunction`, `floquet_wavefunction_t`
- **step methods picked by name: `qlay` picks, and `method` and `tol` steer it**: `IntegratorScipyAdams`, `IntegratorScipyBDF`, `IntegratorScipylsoda`, `IntegratorScipyDop853`, `IntegratorTsit5`, `IntegratorVern7`, `IntegratorVern9`, `IntegratorDiag`, `IntegratorKrylov`, `RouchonSODE`, `EulerSODE`, `Milstein_SODE`, `Taylor1_5_SODE`, `Implicit_Milstein_SODE`, `Implicit_Taylor1_5_SODE`, `PlatenSODE`, `Explicit1_5_SODE`, `PredCorr_SODE`
- **not a state: no state has chance 0**: `zero_ket`
- **rarely used or cosmetic**: `about`, `version_table`, `cite`, `file_data_read`, `file_data_store`, `MidpointNorm`, `complex_array_to_rgb`

## Not checked against QuTiP

- `dnorm`: QuTiP's needs the package cvxpy, so the number is checked against a known one.
- Of the movies only the number of frames is compared.

## QuTiP's sister packages

- **qutip-qip** (circuits): gates are on the parts and on `q` (`A.h`, `q.cx`), a circuit is their product, and pulse-level chips are `q.transmon` in `q.run`.
- **qutip-qoc** (pulse design): `qlay.control`.
- **qutip-jax, qutip-cupy, qutip-cuquantum** (GPU add-ons): not needed, the GPU is built in.
