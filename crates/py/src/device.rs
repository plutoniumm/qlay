use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlay_core::Dev;

/// The GPU in use: its name, kind ("cuda", "metal", "vulkan" or ""), bits, and a note on why there is none, why it is
/// not the best one, or why it stopped being used.
#[pyfunction]
fn device(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let (gpu, note) = crate::wait(py, || (qlay_gpu::gpu().map(|g| (g.name(), g.kind(), g.bits())), qlay_gpu::note()))?;
    let (name, kind, bits) = gpu.unwrap_or(("CPU".into(), "", 64));
    let d = PyDict::new(py);
    d.set_item("name", name)?;
    d.set_item("kind", kind)?;
    d.set_item("bits", bits)?;
    d.set_item("note", note)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(device, m)?)
}
