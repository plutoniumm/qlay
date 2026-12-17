use crate::C;

/// An operator on one part, at the part's largest size. A smaller part uses the top-left block.
#[derive(Clone, Debug)]
pub enum Loc {
    /// `(O v)[i] = vals[i] v[i + off]`
    Band { off: isize, vals: Vec<C> },
    /// row by row
    Full { d: usize, vals: Vec<C> },
}

impl Loc {
    /// At least its norm.
    fn bound(&self) -> f64 {
        match self {
            Loc::Band { vals, .. } => vals.iter().fold(0.0, |m, v| v.norm().max(m)),
            Loc::Full { vals, .. } => vals.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt(),
        }
    }
}

/// A number times at most one `Loc` per part.
#[derive(Clone, Debug, Default)]
pub struct Term {
    /// (part, loc)
    pub f: Vec<(usize, usize)>,
    /// The number, as postfix steps (code, arg).
    pub tape: Vec<(u8, u32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Prog {
    pub dims: Vec<usize>,
    pub cap: Vec<usize>,
    pub batch: usize,
    pub loc: Vec<Loc>,
    pub h: Vec<Term>,
    pub l: Vec<Vec<Term>>,
    pub track: Vec<Vec<Term>>,
    /// Rising times where something in the numbers starts, peaks, ends or has a kink: no step crosses one.
    pub marks: Vec<f64>,
    /// Total chance is left to fall (an H with loss built in), instead of being kept at 1.
    pub fall: bool,
    /// The most columns a step of `V` may hold, 0 for no limit: past it a run gives `Full` with part `usize::MAX`.
    pub most: usize,
    /// (count, batch)
    pub num: Vec<f64>,
    /// Times, and a cubic for each gap between them.
    pub data: Vec<(Vec<f64>, Vec<[C; 4]>)>,
}

impl crate::Job<'_> {
    /// What every engine refuses before it starts, each with the same message: times, tol, sizes and the start.
    pub fn check(&self) -> Result<(), crate::Err> {
        let (p, t, tol, r0, v0) = (self.p, self.t, self.tol, self.r0, self.v0);
        let fail = |m: String| Err(crate::Err::Fail(m));
        if t.is_empty() || t.iter().any(|x| !x.is_finite()) || t.windows(2).any(|w| w[1] < w[0]) {
            return fail(format!("times must be finite and must not fall, got {t:?}"));
        }
        if !(tol > 0.0 && tol < 1.0) || p.batch == 0 {
            return fail(format!("tol must be between 0 and 1 and batch at least 1, got {tol} and {}", p.batch));
        }
        let one = p.dims.iter().product::<usize>() * r0;
        if one == 0
            || p.dims.len() != p.cap.len()
            || p.dims.iter().zip(&p.cap).any(|(d, c)| d > c)
            || (v0.len() != one && v0.len() != one * p.batch)
        {
            return fail(format!(
                "the start has {} numbers, where dims {:?} (cap {:?}) with {r0} columns need {one}, or {} for the batch",
                v0.len(),
                p.dims,
                p.cap,
                one * p.batch
            ));
        }
        if v0.iter().any(|v| !v.is_finite()) {
            return fail("the start is not finite: it holds NaN or infinity".into());
        }
        if v0.chunks(one).any(|v| v.iter().all(|v| v.norm_sqr() == 0.0)) {
            return fail("the start has chance 0: it is all zeros".into());
        }
        Ok(())
    }
}

/// The most steps a run may take.
pub const MOST: f64 = 1e8;

impl Prog {
    /// The longest of `h`, `h/2`, `h/4`... from time `t` in which a step can see every number of H and L move: a cubic
    /// through four even points hits five uneven ones, to 5 % of the number, to an effect under `tol / 10`, or to what
    /// rounding the time does to it. It finds a fast drive, also one that is 0 at all the step's own times. A lone pulse
    /// is found by `marks`. Where the number of a jump has a kink, as the root of a rate that touches 0 does, it may
    /// still act smoothly, as it acts by products of two: these then must fit to that effect.
    pub fn clear(&self, t: f64, mut h: f64, tol: f64) -> f64 {
        // the terms with different numbers, each with the size of all that its number scales
        let each = |terms: &[Term]| {
            let mut all: Vec<(Term, f64)> = vec![];
            for k in terms {
                let size = k.f.iter().map(|&(_, o)| self.loc[o].bound()).product::<f64>();
                match all.iter_mut().find(|a| a.0.tape == k.tape) {
                    Some(a) => a.1 += size,
                    None => all.push((k.clone(), size)),
                }
            }
            all
        };
        let mut all: Vec<(Term, Option<Term>, f64)> = each(&self.h).into_iter().map(|(k, s)| (k, None, s)).collect();
        for l in &self.l {
            let l = each(l);
            for (i, (a, x)) in l.iter().enumerate() {
                all.extend(l[i..].iter().map(|(b, y)| (a.clone(), Some(b.clone()), x * y)));
            }
        }
        let moves = |k: &Term| k.tape.iter().any(|c| c.0 == 1);
        all.retain(|(a, b, _)| moves(a) || b.as_ref().is_some_and(moves));
        let near = |h: f64, at: &dyn Fn(f64) -> C, share: f64, size: f64| {
            let y = [0.0, 1.0, 2.0, 3.0].map(|i| at(t + h * i / 3.0));
            [0.0913, 0.2347, 0.4469, 0.6018, 0.8737].iter().all(|x| {
                let u = 3.0 * x;
                let (a, b1, c, d) = (u, u - 1.0, u - 2.0, u - 3.0);
                let cubic = y[0] * (-b1 * c * d / 6.0) + y[1] * (a * c * d / 2.0) - y[2] * (a * b1 * d / 2.0)
                    + y[3] * (a * b1 * c / 6.0);
                let z = at(t + h * x);
                let big = y.iter().fold(z.norm(), |m, v| m.max(v.norm()));
                let off = (z - cubic).norm();
                // what rounding the time does, where it leaves most of the number
                let known = || {
                    let moved = |s: f64| (at(s + crate::tick(s)) - at(s)).norm();
                    (0..4).map(|i| moved(t + h * i as f64 / 3.0)).fold(0.0, f64::max)
                };
                off <= share * big
                    || h * off * size <= (tol / 10.0).max(f64::EPSILON)
                    || off <= big / 2.0 && known() <= big / 16.0 && off <= 8.0 * known()
            })
        };
        let sees = |h: f64, (p, q, size): &(Term, Option<Term>, f64), b: usize| {
            let (p, only) = (|t: f64| self.eval(&p.tape, t, b), f64::INFINITY);
            let Some(q) = q else { return near(h, &p, 0.05, *size) };
            let q = |t: f64| self.eval(&q.tape, t, b);
            near(h, &p, 0.05, only) && near(h, &q, 0.05, only) || near(h, &|t| p(t) * q(t).conj(), 0.0, *size)
        };
        for _ in 0..80 {
            if all.iter().all(|k| (0..self.batch).all(|b| sees(h, k, b))) {
                break;
            }
            h /= 2.0;
        }
        h
    }

    /// The size of `H` and of the jumps, squared, at time `t`, and of what rounding the time changes in it: the largest
    /// batch entry.
    pub fn size(&self, t: f64) -> (f64, f64) {
        let each = |terms: &[Term], b: usize| {
            terms.iter().fold((0.0, 0.0), |(all, off), k| {
                let size = k.f.iter().map(|&(_, o)| self.loc[o].bound()).product::<f64>();
                let z = self.eval(&k.tape, t, b);
                let moved = (self.eval(&k.tape, t + crate::tick(t), b) - z).norm();
                (all + size * z.norm(), off + size * moved)
            })
        };
        let squares = |b: usize| self.l.iter().map(move |l| each(l, b)).map(|(all, off)| (all * all, 2.0 * all * off));
        (0..self.batch)
            .map(|b| squares(b).fold(each(&self.h, b), |s, x| (s.0 + x.0, s.1 + x.1)))
            .fold((0.0, 0.0), |m, x| (x.0.max(m.0), x.1.max(m.1)))
    }

    /// What rounding the time does to the error estimate of a step of `h` from `t`, at least: a number that rises
    /// steeply late in a run is known no better than to what it changes in a `tick`. An error under it is counted, but
    /// no shorter step would lower it.
    pub fn blur(&self, t: f64, h: f64) -> f64 {
        // the weights of DOP853's estimate add up to 4, taken twice, for both sides of rho
        16.0 * h * [0.1, 0.3, 0.5, 0.7, 0.9].map(|x| self.size(t + h * x).1).into_iter().fold(0.0, f64::max)
    }

    /// Fails when steps of `h` from `t` to `end` are over `MOST`. Ask only after many such steps in a row, as a few come
    /// right after a narrow edge. A short burst says nothing of the rest: 16 later times show whether what moves stays as
    /// large as it is, where the part that stays still would not ask for such steps.
    pub fn lasts(&self, t: f64, h: f64, end: f64) -> Result<(), crate::Err> {
        let moves = |k: &Term| k.tape.iter().any(|c| c.0 == 1 || c.0 == 10);
        let only = |m: bool| Prog {
            h: self.h.iter().filter(|k| moves(k) == m).cloned().collect(),
            l: self.l.iter().filter(|l| l.iter().any(moves) == m).cloned().collect(),
            ..self.clone()
        };
        let (still, moving) = (h * only(false).size(t).0 > 0.01, only(true));
        let now = [0.0, 0.3, 0.6, 1.0].map(|x| moving.size(t + h * x).0).into_iter().fold(0.0, f64::max);
        let same = |i: &i32| still || moving.size(t + (end - t) * (f64::from(*i) + 0.618) / 16.0).0 * 10.0 >= now;
        let left = (end - t) / h / 16.0 * (0..16).filter(same).count() as f64;
        if left <= MOST {
            return Ok(());
        }
        Err(crate::Err::Fail(format!(
            "this run would take about {left:.0e} steps, too many: shorten it, or make H smaller or slower"
        )))
    }

    /// Whether no number of H and L changes from `t` until `end`, the next mark: between the edges of a `q.step`. It
    /// looks where `clear` does, also at the end, as the mark of a lone pulse is its middle.
    pub fn rests(&self, t: f64, end: f64) -> bool {
        let same = |k: &Term, b: usize| {
            let z = self.eval(&k.tape, t, b);
            [0.0913, 0.2347, 1.0 / 3.0, 0.4469, 0.6018, 2.0 / 3.0, 0.8737, 1.0]
                .iter()
                .all(|x| self.eval(&k.tape, t + (end - t) * x, b) == z)
        };
        self.l.iter().flatten().chain(&self.h).all(|k| (0..self.batch).all(|b| same(k, b)))
    }

    /// Every term's number at time `t`, (terms, batch).
    pub fn coef(&self, terms: &[Term], t: f64) -> Vec<C> {
        terms.iter().flat_map(|k| (0..self.batch).map(move |b| self.eval(&k.tape, t, b))).collect()
    }

    fn eval(&self, tape: &[(u8, u32)], t: f64, b: usize) -> C {
        let mut s: Vec<C> = Vec::with_capacity(8);
        for &(code, arg) in tape {
            let v = match code {
                0 => self.num[arg as usize * self.batch + b].into(),
                1 => t.into(),
                11 => C::i(),
                _ => {
                    let y = s.pop().expect("tape");
                    match code {
                        2 => s.pop().expect("tape") + y,
                        3 => s.pop().expect("tape") * y,
                        4 => s.pop().expect("tape") / y,
                        5 => pow(s.pop().expect("tape"), y),
                        6 => y.sin(),
                        7 => y.cos(),
                        8 => y.exp(),
                        9 => y.conj(),
                        10 => self.cubic(arg as usize, y.re),
                        _ => panic!("unknown tape code {code}"),
                    }
                }
            };
            s.push(v);
        }
        s.pop().expect("tape")
    }

    fn cubic(&self, k: usize, t: f64) -> C {
        let (x, c) = &self.data[k];
        let t = t.clamp(x[0], x[x.len() - 1]);
        let i = x.partition_point(|&y| y <= t).clamp(1, c.len()) - 1;
        let u = t - x[i];
        c[i][0] + u * (c[i][1] + u * (c[i][2] + u * c[i][3]))
    }
}

/// Exact for real numbers, where `powc` gives NaN at 0.
fn pow(x: C, y: C) -> C {
    if y.im == 0.0 && y.re.fract() == 0.0 && y.re.abs() < 64.0 {
        x.powi(y.re as i32)
    } else if x.im == 0.0 && y.im == 0.0 && x.re >= 0.0 {
        x.re.powf(y.re).into()
    } else {
        x.powc(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One qubit with H = f(t) x, f given by its tape.
    fn drive(tape: Vec<(u8, u32)>, num: Vec<f64>) -> Prog {
        let loc = vec![Loc::Full { d: 2, vals: [0.0, 1.0, 1.0, 0.0].map(C::from).to_vec() }];
        Prog {
            dims: vec![2],
            cap: vec![2],
            batch: 1,
            loc,
            h: vec![Term { f: vec![(0, 0)], tape }],
            num,
            ..Default::default()
        }
    }

    #[test]
    fn a_start_of_nan_or_zeros_is_refused() {
        let p = drive(vec![(0, 0)], vec![1.0]);
        let check = |v0: &[C]| crate::Job { p: &p, v0, r0: 1, t: &[0.0, 1.0], tol: 1e-4, keep: false }.check();
        assert!(check(&[C::new(1.0, 0.0), C::default()]).is_ok());
        for (v0, says) in [([C::new(f64::NAN, 0.0), C::default()], "not finite"), ([C::default(); 2], "chance 0")] {
            assert!(matches!(check(&v0), Err(crate::Err::Fail(m)) if m.contains(says)));
        }
    }

    #[test]
    fn clear_sees_a_fast_drive_and_leaves_the_rest() {
        let tau = std::f64::consts::TAU;
        let sin = drive(vec![(0, 0), (1, 0), (3, 0), (6, 0)], vec![tau]); // sin(2 pi t) is 0 at every whole time
        for t in [0.0, 1.0, 0.3] {
            let h = sin.clear(t, 96.0, 1e-4);
            assert!((0.1..0.8).contains(&h), "{h}");
        }
        let weak = drive(vec![(0, 0), (1, 0), (3, 0), (6, 0), (0, 1), (3, 0)], vec![tau, 1e-9]);
        assert_eq!(weak.clear(0.0, 96.0, 1e-4), 96.0); // too weak to matter
        let still = drive(vec![(0, 0)], vec![3.0]);
        assert_eq!(still.clear(0.0, 96.0, 1e-4), 96.0);
        let ramp = drive(vec![(1, 0), (1, 0), (3, 0)], vec![]); // t^2 is its own cubic
        assert_eq!(ramp.clear(0.0, 96.0, 1e-12), 96.0);
        // exp(-t^2 / 2) far out in its tail, where it no longer matters, and at its side, where it does
        let gauss = drive(vec![(1, 0), (1, 0), (3, 0), (0, 0), (3, 0), (8, 0)], vec![-0.5]);
        assert_eq!(gauss.clear(8.0, 4.0, 1e-4), 4.0);
        assert!(gauss.clear(-3.0, 12.0, 1e-4) <= 3.0);
        // a jump whose rate 1 + sin(2 pi t) touches 0 at 3/4, where its root has a kink
        let rate = vec![(0, 1), (0, 0), (1, 0), (3, 0), (6, 0), (2, 0), (0, 2), (5, 0)];
        let mut touch = drive(rate, vec![tau, 1.0, 0.5]);
        touch.l = vec![std::mem::take(&mut touch.h)];
        for t in [0.7, 0.75 - 1e-9, 0.75] {
            let h = touch.clear(t, 96.0, 1e-9);
            assert!((0.003..0.8).contains(&h), "{h}");
        }
        // the same job in other units takes the same steps
        let fast = drive(vec![(0, 0), (1, 0), (3, 0), (6, 0), (0, 1), (3, 0)], vec![tau * 1e9, 1e9]);
        assert_eq!(fast.clear(0.0, 96e-9, 1e-4) * 1e9, sin.clear(0.0, 96.0, 1e-4));
    }
}
