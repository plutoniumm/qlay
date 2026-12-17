//! A GPU that fails in a run hands the job to the CPU, says so once, and is not used again. A file of its own, as it
//! retires the GPU for the whole test process.
use qlay_core::Err as E;
use qlay_gpu::{gpu, note, run};

#[test]
fn a_gpu_that_fails_hands_the_job_to_the_cpu() {
    if gpu().is_none() {
        return println!("skipped: {}", note());
    }
    let answer = run("gpu", 0, 0, 1.0, |_| Err::<(), _>(E::Fail("no steady state".into())), || Ok(()));
    assert!(matches!(answer, Err(E::Fail(m)) if m == "no steady state"), "an engine's own error is an answer");
    let full = run("gpu", 0, 0, 1.0, |_| Err::<(), _>(E::Full { part: 1, t: 0.5 }), || Ok(()));
    assert!(matches!(full, Err(E::Full { part: 1, .. })));

    let (got, name) = run("gpu", 0, 0, 1.0, |_| -> Result<u8, E> { panic!("device lost") }, || Ok(7)).unwrap();
    assert_eq!((got, name.as_str()), (7, "CPU"));
    assert!(note().contains("device lost"), "{}", note());
    assert!(run("gpu", 0, 0, 1.0, |_| Ok(1), || Ok(2)).is_err(), "a GPU that failed is not used again");
    assert_eq!(run("auto", usize::MAX, 0, 1.0, |_| Ok(1), || Ok(2)).unwrap(), (2, "CPU".into()));
}
