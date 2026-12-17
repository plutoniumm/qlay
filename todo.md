# To do

Faults and gaps that are known. Speed is in [ideas.md](ideas.md). What is left out of QuTiP is in the
[coverage file](docs/superpowers/specs/2026-12-16-qlay-coverage.md).

## Answers that could be wrong

- [ ] `q.steady`: one very slow chain of 4 qubits was 1.1e-6 off at `tol=1e-7`. Find out if qlay or the reference is wrong.
- [ ] `q.eig` over a list: a value where H has no lowest energy can hide behind one with a deeper energy.
- [ ] `r.sem` is 0 where no counter clicked in any run, though the mean can be 0.03 off. `sem=` does not trust that 0.
- [ ] `r.err` leaves out what cutting to a set `dim` adds. It is at most `tol`.
- [ ] `q.data` joins points so that it never overshoots. A cosine through 101 points is 7e-5 off for it. Offer a smooth curve too?

## Refused, though nature allows it

- [ ] 14 leaky qubits with the default 500 random runs: "about 408 do". `shots=400` works. Run the shots in groups, so that any number fits.
- [ ] `r.mean(A.z)` on a run that kept only its last state, though `A.n` was followed and `z = 1 - 2n`.
- [ ] `device="gpu"` with 20 qubits: refused for rounding, but only at the end of the run.
- [ ] `c.S(3)`: stops at 4,096 levels.
- [ ] `q.steady` above about 450 photons, unless you set a size. With `dim=1024`, 500 photons took over 110 s.
- [ ] `q.eig` of `-2*x**2 + 0.05*x**4` with no `c.n`: says "Check the signs in H", but they are right.
- [ ] `bath.run` with only `noise=`, going on from an earlier run, when a rate below 0 undoes noise of that earlier run. One run over the whole time works.
- [ ] `q.eig` above 2,048 levels when H joins everything, such as ten qubits with very different energies.

## Slower than QuTiP

- [ ] Driven qubits without noise: 6 take 2.3 ms for 0.7, 10 take 9.7 ms for 8.5.
- [ ] Small models with `q.mean`: 4 to 15 times slower, 15 to 110 ms.
- [ ] 60 spins that each have their own noise: 4.0 s for 3.2. Above 126 they are refused.
- [ ] `q.steady` of one mode at 800 levels: 20 to 27 s for 12, with a fifth of the memory.

## Waiting and messages

- [ ] Stop takes 10 s or more in a large `q.steady` (1,024 levels). Everywhere else it is under 1 s.
- [ ] A very strong reset beside a part that keeps oscillating is right but slow: 1.3 s at a rate of 3e5, 41 s at 1e7.
- [ ] Photons that grow for ever are refused after 3 to 15 s, one case after 61 s. `q.steady` with squeezing less than 1% over the limit can take minutes.
- [ ] A refused size should name the size that would do, as states already do.
- [ ] The core stops with a raw error on a broken job. Only a direct call to `_core` can reach that.

## Building

- [ ] A coming Rust version will refuse 11 lines in `crates/gpu/src/lib.rs` such as `F::new(0.0)`. Write `0.0_f32`.

## Not tried yet

- [ ] Linux: no package built (needs a container tool), and workers made by fork (`tests/test_fork.py`) only ran on a Mac.
- [ ] Windows packages are built but never run. The same for Macs with an Intel chip.
- [ ] GPU: only Apple Metal was run. NVIDIA (CUDA) and Vulkan were not.
