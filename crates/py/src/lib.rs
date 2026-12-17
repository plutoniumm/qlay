//! qlay._core: the one Python extension. Each function has its own file. The formats are in docs/contract.md section 4.
use pyo3::exceptions::{PyException, PyKeyboardInterrupt};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict};
use qlay_core::{Err, Loc, Out, Prog, Term, C};

mod device;
mod eig;
mod flow;
mod hier;
mod jump;
mod solve;
mod steady;
mod watch;
mod wigner;

pyo3::create_exception!(_core, Full, PyException);
pyo3::create_exception!(_core, Fail, PyException);

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // faer splits its work 8 ways whatever the pool size, so answers do not move with the thread count
    faer::set_global_parallelism(faer::Par::rayon(8));
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("Full", m.py().get_type::<Full>())?;
    m.add("Fail", m.py().get_type::<Fail>())?;
    device::register(m)?;
    eig::register(m)?;
    flow::register(m)?;
    hier::register(m)?;
    jump::register(m)?;
    solve::register(m)?;
    steady::register(m)?;
    watch::register(m)?;
    wigner::register(m)
}

pub fn raise(e: Err) -> PyErr {
    match e {
        // no part: more columns than `most`
        Err::Full { part, t } => Full::new_err((if part == usize::MAX { -1 } else { part as i64 }, t)),
        // the stop button, pressed during a run on another thread
        Err::Fail(why) if why == "stopped" => PyKeyboardInterrupt::new_err(()),
        Err::Fail(why) => Fail::new_err(why),
    }
}

/// Runs an engine on its own thread with the GIL let go, and every 0.1 s looks for Ctrl-C or a notebook's stop
/// button. On one it stops every engine, waits for this one to come back, and raises the KeyboardInterrupt.
pub fn wait<T: Send>(py: Python<'_>, f: impl FnOnce() -> T + Send) -> PyResult<T> {
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    // not a channel: there this thread would park on a semaphore that std made once for it, and on macOS a forked
    // process cannot use its parent's. So too each path joins the job, or the end of `scope` would park.
    let (done, bell) = (&std::sync::Mutex::new(None), &std::sync::Condvar::new());
    std::thread::scope(|s| {
        let job = s.spawn(move || {
            let out = catch_unwind(AssertUnwindSafe(|| qlay_gpu::own(f)));
            *done.lock().unwrap() = Some(out);
            bell.notify_one();
        });
        loop {
            let got = py.detach(|| {
                let tenth = std::time::Duration::from_millis(100);
                bell.wait_timeout_while(done.lock().unwrap(), tenth, |x| x.is_none()).unwrap().0.take()
            });
            if let Some(out) = got {
                job.join().unwrap();
                return Ok(out.unwrap_or_else(|e| resume_unwind(e)));
            }
            if let Err(e) = py.check_signals() {
                qlay_core::stop(true);
                let _ = py.detach(|| job.join());
                qlay_core::stop(false);
                return Err(e);
            }
        }
    })
}

pub fn floats(b: &[u8]) -> Vec<f64> {
    b.as_chunks().0.iter().map(|&x| f64::from_le_bytes(x)).collect()
}

pub fn complexes(b: &[u8]) -> Vec<C> {
    floats(b).as_chunks().0.iter().map(|&[re, im]| C::new(re, im)).collect()
}

pub fn pack<'py>(py: Python<'py>, x: &[f64]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

pub fn pack_c<'py>(py: Python<'py>, x: &[C]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &x.iter().flat_map(|x| [x.re, x.im]).flat_map(f64::to_le_bytes).collect::<Vec<u8>>())
}

type RawTerm = (Vec<(usize, usize)>, Vec<(u8, u32)>);

pub fn prog(d: &Bound<'_, PyDict>) -> PyResult<Prog> {
    fn get<'py, T: for<'a> FromPyObject<'a, 'py, Error: Into<PyErr>>>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<T> {
        d.as_any().get_item(k)?.extract().map_err(Into::into)
    }
    let terms = |x: Vec<RawTerm>| x.into_iter().map(|(f, tape)| Term { f, tape }).collect::<Vec<_>>();
    Ok(Prog {
        dims: get(d, "dims")?,
        cap: get(d, "cap")?,
        batch: get(d, "batch")?,
        loc: get::<Vec<(Option<isize>, usize, PyBackedBytes)>>(d, "loc")?
            .into_iter()
            .map(|(off, d, b)| match off {
                Some(off) => Loc::Band { off, vals: complexes(&b) },
                None => Loc::Full { d, vals: complexes(&b) },
            })
            .collect(),
        h: terms(get(d, "h")?),
        l: get::<Vec<Vec<RawTerm>>>(d, "l")?.into_iter().map(terms).collect(),
        track: get::<Vec<Vec<RawTerm>>>(d, "track")?.into_iter().map(terms).collect(),
        marks: match d.get_item("marks")? {
            Some(b) => floats(&b.extract::<PyBackedBytes>()?),
            None => vec![],
        },
        fall: !d.get_item("norm")?.map(|b| b.extract::<bool>()).transpose()?.unwrap_or(true),
        most: d.get_item("most")?.map(|b| b.extract::<usize>()).transpose()?.unwrap_or(0),
        num: floats(&get::<PyBackedBytes>(d, "num")?),
        data: get::<Vec<(PyBackedBytes, PyBackedBytes)>>(d, "data")?
            .into_iter()
            .map(|(t, c)| (floats(&t), complexes(&c).as_chunks().0.to_vec()))
            .collect(),
    })
}

/// The clicks of each run as two arrays: how many it has, and (time, jump) of each, one run after another.
pub fn clicks(d: &Bound<'_, PyDict>, all: &[Vec<(f64, usize)>]) -> PyResult<()> {
    d.set_item("count", pack(d.py(), &all.iter().map(|c| c.len() as f64).collect::<Vec<_>>()))?;
    d.set_item("clicks", pack(d.py(), &all.iter().flatten().flat_map(|&(t, k)| [t, k as f64]).collect::<Vec<_>>()))
}

pub fn dict<'py>(py: Python<'py>, o: Out, dev: &str) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dims", o.dims)?;
    d.set_item("r", o.r)?;
    d.set_item("v", o.v.iter().map(|b| b.iter().map(|v| pack_c(py, v)).collect()).collect::<Vec<Vec<_>>>())?;
    d.set_item("mean", pack_c(py, &o.mean))?;
    d.set_item("sem", pack(py, &o.sem))?;
    d.set_item("err", pack(py, &o.err))?;
    d.set_item("steps", o.steps)?;
    d.set_item("dev", dev)?;
    Ok(d)
}
