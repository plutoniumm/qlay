use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyDict;
use qlay_core::{Cpu, Job};

/// Random runs: docs/contract.md section 4.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn jump<'py>(
    py: Python<'py>,
    prog: &Bound<'py, PyDict>,
    v0: PyBackedBytes,
    r0: usize,
    t: PyBackedBytes,
    tol: f64,
    shots: usize,
    seed: u64,
    dev: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (p, v0, t) = (crate::prog(prog)?, crate::complexes(&v0), crate::floats(&t));
    let job = Job { p: &p, v0: &v0, r0, t: &t, tol, keep: false };
    let size = p.cap.iter().product::<usize>().saturating_mul(p.batch).saturating_mul(shots);
    // jump's GPU wins only from about 1 << 19 numbers (an M4 Max, release build), above `run`'s own line, as runs
    // that jump are redone on the CPU. Measure again when either changes.
    let dev = if dev == "auto" && size < 1 << 19 { "cpu" } else { dev };
    // ponytail: 1000 steps is a guess made before the run. Pass the real count if 32-bit choices go wrong.
    let ((out, clicks), dev) = crate::wait(py, || {
        qlay_gpu::run(
            dev,
            size,
            1000,
            tol,
            |g| qlay_jump::clicks(g, &job, shots, seed),
            || qlay_gpu::solo(p.batch, size, || qlay_jump::clicks(&Cpu, &job, shots, seed)),
        )
    })?
    .map_err(crate::raise)?;
    let d = crate::dict(py, out, &dev)?;
    crate::clicks(&d, &clicks)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(jump, m)?)
}
