use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlay_core::Cpu;

/// `steady(prog, tol, dev)`: where each batch entry settles, as in docs/contract.md section 4.
#[pyfunction]
#[pyo3(name = "steady")]
fn run<'py>(py: Python<'py>, prog: &Bound<'py, PyDict>, tol: f64, dev: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = crate::prog(prog)?;
    // Only "gpu" takes the GPU: it can only apply the terms, and the dense work stays here, so it is slower.
    // "cpu" and "gpu" never read the size and step guess.
    let dev = if dev == "auto" { "cpu" } else { dev };
    let (o, dev) = crate::wait(py, || {
        qlay_gpu::run(dev, 0, 0, tol, |g| qlay_solve::steady(g, &p, tol), || qlay_solve::steady(&Cpu, &p, tol))
    })?
    .map_err(crate::raise)?;
    let d = PyDict::new(py);
    d.set_item("dims", o.dims.iter().map(|x| &x[0]).collect::<Vec<_>>())?;
    d.set_item("r", o.r.iter().map(|x| x[0]).collect::<Vec<_>>())?;
    d.set_item("v", o.v.iter().map(|x| crate::pack_c(py, &x[0])).collect::<Vec<_>>())?;
    d.set_item("err", crate::pack(py, &o.err))?;
    d.set_item("steps", o.steps)?;
    d.set_item("dev", dev)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)
}
