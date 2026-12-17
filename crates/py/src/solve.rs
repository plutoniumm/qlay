use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyDict;

/// `solve(prog, b, w, tol, keep=True)`: `X` with `(i w - L) X = b` for each `w`, as in docs/contract.md section 8.
/// `x` c128 (len w, D, D), only when `keep`, `mean` c128 (len w, track), `err` f64 (len w): the error of `x` as a part of its size.
#[pyfunction]
#[pyo3(signature = (prog, b, w, tol, keep=true))]
fn solve<'py>(
    py: Python<'py>,
    prog: &Bound<'py, PyDict>,
    b: PyBackedBytes,
    w: PyBackedBytes,
    tol: f64,
    keep: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (p, b, w) = (crate::prog(prog)?, crate::complexes(&b), crate::floats(&w));
    let (x, mean, err) = crate::wait(py, || qlay_solve::solve(&p, &b, &w, tol, keep))?.map_err(crate::raise)?;
    let d = PyDict::new(py);
    if keep {
        d.set_item("x", crate::pack_c(py, &x))?;
    }
    d.set_item("mean", crate::pack_c(py, &mean))?;
    d.set_item("err", crate::pack(py, &err))?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve, m)?)
}
