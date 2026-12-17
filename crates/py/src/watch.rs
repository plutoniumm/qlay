use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyDict;
use qlay_core::{Err, Job};

/// Watched runs: docs/contract.md section 8.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn watch<'py>(
    py: Python<'py>,
    prog: &Bound<'py, PyDict>,
    v0: PyBackedBytes,
    r0: usize,
    t: PyBackedBytes,
    tol: f64,
    shots: usize,
    seed: u64,
    kind: Vec<u8>,
    eff: Vec<f64>,
    dev: &str,
    record: Option<PyBackedBytes>,
) -> PyResult<Bound<'py, PyDict>> {
    if dev == "gpu" {
        return Err(crate::raise(Err::Fail("watched runs go on the CPU: leave device out".into())));
    }
    let (p, v0, t) = (crate::prog(prog)?, crate::complexes(&v0), crate::floats(&t));
    let job = Job { p: &p, v0: &v0, r0, t: &t, tol, keep: false };
    let record = record.map(|y| crate::floats(&y));
    let a = crate::wait(py, || qlay_watch::watch(&job, shots, seed, &kind, &eff, record.as_deref()))?
        .map_err(crate::raise)?;
    let d = crate::dict(py, a.out, "CPU")?;
    d.set_item("record", crate::pack(py, &a.record))?;
    d.set_item("runs", crate::pack_c(py, &a.runs))?;
    crate::clicks(&d, &a.clicks)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(watch, m)?)
}
