use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyDict;
use qlay_core::Job;

/// A state through time: docs/contract.md section 4.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn flow<'py>(
    py: Python<'py>,
    prog: &Bound<'py, PyDict>,
    v0: PyBackedBytes,
    r0: usize,
    t: PyBackedBytes,
    tol: f64,
    keep: bool,
    dev: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (p, v0, t) = (crate::prog(prog)?, crate::complexes(&v0), crate::floats(&t));
    let job = Job { p: &p, v0: &v0, r0, t: &t, tol, keep };
    let d = p.dims.iter().product();
    let cols = match () {
        _ if qlay_flow::fuller(&p, d, r0, tol) => d, // rho itself
        _ if p.l.is_empty() => r0,
        // V with noise holds few columns (two leaky modes: at most 9), but applies H so often for each number it reads
        // back that an M4 Max's GPU wins from 16 000 to 28 000 levels: as a block of 48. In a sweep the CPU runs the
        // entries side by side, and the GPU wins from 35 000 to 150 000 levels in all: as one of 16
        _ => r0.max(if p.batch > 1 { 16 } else { 48 }),
    };
    let size = p.batch * d * cols;
    // a step or twenty per asked time
    let (out, dev) = crate::wait(py, || {
        let cpu = || qlay_gpu::solo(p.batch, size, || qlay_flow::each(&job));
        qlay_gpu::run(dev, size, 20 * t.len(), tol, |g| qlay_flow::flow(g, &job), cpu)
    })?
    .map_err(crate::raise)?;
    crate::dict(py, out, &dev)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(flow, m)?)
}
