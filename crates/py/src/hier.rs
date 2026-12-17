use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyDict;
use qlay_core::Prog;

/// What both take from Python: `damp` c128 (m), and `links` as a pair of i64 (n, 4) and c128 (n).
type Links = (PyBackedBytes, PyBackedBytes);

fn job<T: Send>(
    py: Python<'_>,
    p: &Prog,
    m: usize,
    damp: &[u8],
    links: &Links,
    f: impl FnOnce(&qlay_hier::Hier) -> Result<T, qlay_core::Err> + Send,
) -> PyResult<T> {
    let k: Vec<i64> = links.0.as_chunks().0.iter().map(|&x| i64::from_le_bytes(x)).collect();
    let (damp, c) = (crate::complexes(damp), crate::complexes(&links.1));
    let j = qlay_hier::Hier { p, m, damp: &damp, links: k.as_chunks().0, c: &c };
    crate::wait(py, || f(&j))?.map_err(crate::raise)
}

/// `hier(prog, m, damp, links, x0, t, tol, keep)`: m coupled matrices through time, docs/contract.md section 8. Gives x
/// (a list of bytes), x1 (bytes), err (a float) and steps.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hier<'py>(
    py: Python<'py>,
    prog: &Bound<'py, PyDict>,
    m: usize,
    damp: PyBackedBytes,
    links: Links,
    x0: PyBackedBytes,
    t: PyBackedBytes,
    tol: f64,
    keep: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (p, x0, t) = (crate::prog(prog)?, crate::complexes(&x0), crate::floats(&t));
    let o = job(py, &p, m, &damp, &links, |j| qlay_hier::hier(j, &x0, &t, tol, keep))?;
    let d = PyDict::new(py);
    d.set_item("x", o.x.iter().map(|x| crate::pack_c(py, x)).collect::<Vec<_>>())?;
    d.set_item("x1", crate::pack_c(py, &o.x1))?;
    d.set_item("err", o.err)?;
    d.set_item("steps", o.steps)?;
    Ok(d)
}

/// `settle(prog, m, damp, links, tol)`: where they settle. Gives x (bytes), err (a float) and steps.
#[pyfunction]
fn settle<'py>(
    py: Python<'py>,
    prog: &Bound<'py, PyDict>,
    m: usize,
    damp: PyBackedBytes,
    links: Links,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let p = crate::prog(prog)?;
    let o = job(py, &p, m, &damp, &links, |j| qlay_hier::settle(j, tol))?;
    let d = PyDict::new(py);
    d.set_item("x", crate::pack_c(py, &o.x[0]))?;
    d.set_item("err", o.err)?;
    d.set_item("steps", o.steps)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hier, m)?)?;
    m.add_function(wrap_pyfunction!(settle, m)?)
}
