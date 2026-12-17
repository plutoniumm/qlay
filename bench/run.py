"""Speed and memory of qlay against QuTiP's best settings, CPU against CPU, at equal accuracy.

python bench/run.py [JOB...]          the table: qlay is run now, QuTiP is read from bench/qutip.json
python bench/run.py qutip [JOB...]    record QuTiP's side: bench/ref/JOB.npz (its tight answer) and bench/qutip.json

Build the core for speed first: python setup.py -q build_rust --inplace --release (./do develop is not for timing).

Each job runs in a fresh process, so peak memory is its own. Times are the best of REPEAT runs, since other work
shares the machine. A job runs at tol 1e-4, or at the tol after its @. It fails when qlay is slower on a job of 100
levels or more, misses tol, or uses over 100 MB and either more than QuTiP did or (all but steady) over 10 copies of
the state. A copy is the density matrix, 16 D^2 bytes, per swept value. QuTiP's MB leaves out its parallel workers
(jump500, sweep100), so there it reads low.
"""

import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # this checkout's qlay
TOL, REPEAT, SHOTS = 1e-4, 3, 500
JOBS = "cat100 cat200 cat200@1e-6 modes2q modes2q@1e-6 transmon chain8 jump500 steady sweep100".split()
SWEEP = np.linspace(-1, 1, 100)


def rss():  # bytes in use now
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out) * 1024


def peak():  # the most bytes ever in use
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def timed(f):
    t0 = time.perf_counter()
    out = f()
    return time.perf_counter() - t0, out


def dist(a, b):  # trace distance
    return abs(np.linalg.eigvalsh(a - b)).sum() / 2


def lowrank(rho):  # V with V V^dag = rho, dropping weights under 1e-12
    w, u = np.linalg.eigh((rho + rho.conj().T) / 2)
    keep = w > 1e-12
    return u[:, keep] * np.sqrt(w[keep])


def tol(job):
    return float(job.partition("@")[2] or TOL)


def base(job):  # the job whose answer key it shares
    return {"jump500": "chain8"}.get(job, job.partition("@")[0])


def ref(job):
    with np.load(f"{HERE}/ref/{base(job)}.npz") as z:
        return [z[f"arr_{i}"] @ z[f"arr_{i}"].conj().T for i in range(len(z.files))]


def transmon(EJ=20, EC=0.25, d=5, m=20):
    """Energies and charge in the energy basis, cut to d levels, with <k|charge|k+1> > 0 so the basis is fixed."""
    n = np.arange(-m, m + 1)
    e, w = np.linalg.eigh(np.diag(4 * EC * n**2) - EJ / 2 * (np.eye(2 * m + 1, k=1) + np.eye(2 * m + 1, k=-1)))
    c = w[:, :d].T @ np.diag(n) @ w[:, :d]
    s = np.cumprod(np.r_[1, np.sign(np.diag(c, 1))])
    return np.diag(e[:d] - e[0]), c * np.outer(s, s)


# ---------------------------------------------------------------- QuTiP


def qutip_job(job):
    """(D, solve(options) -> final density matrices, the options to try, the tight options for the answer key)"""
    import qutip as qt

    job = job.partition("@")[0]

    def me(H, psi, t, c):
        def solve(o):
            o = {**o, "progress_bar": False}
            return [qt.mesolve(H, qt.ket2dm(psi), t, c, options=o).final_state.full()]

        return psi.shape[0], solve, ME, TIGHT

    def on(op, i, dims):  # op on part i of parts with sizes dims
        return qt.tensor([op if j == i else qt.qeye(d) for j, d in enumerate(dims)])

    if job.startswith("cat"):
        N = int(job[3:])
        a = qt.destroy(N)
        cat = (qt.coherent(N, 2, method="analytic") + qt.coherent(N, -2, method="analytic")).unit()
        return me(-0.5 * a.dag() ** 2 * a**2, cat, [0, 2], [0.1**0.5 * a])
    if job == "modes2q":
        dims = [15, 15, 2]
        a, b, s = (on(qt.destroy(d), i, dims) for i, d in enumerate(dims))
        H0 = a.dag() * a + 1.2 * b.dag() * b + 1.1 * s.dag() * s
        H0 += 0.1 * (a.dag() * s + a * s.dag() + b.dag() * s + b * s.dag())
        H = [H0, [0.2 * (a + a.dag()), lambda t: np.cos(t)], [0.2 * (b + b.dag()), lambda t: np.cos(1.2 * t)]]
        psi = qt.tensor([qt.basis(d, 0) for d in dims])
        return me(H, psi, [0, 20], [0.05**0.5 * a, 0.05**0.5 * b, 0.02**0.5 * s])
    if job == "transmon":
        dims, (E, Q) = [5, 30], transmon()
        T, n, c = on(qt.Qobj(E), 0, dims), on(qt.Qobj(Q), 0, dims), on(qt.destroy(30), 1, dims)
        H = [T + 7 * c.dag() * c + 0.1 * n * (c + c.dag()), [0.05 * n, lambda t: np.cos(6 * t)]]
        psi = qt.tensor([qt.basis(d, 0) for d in dims])
        return me(H, psi, [0, 20], [0.01**0.5 * c, 0.005**0.5 * on(qt.destroy(5), 0, dims)])
    if job in ("chain8", "jump500"):
        dims = [2] * 8
        H = 0
        for i in range(7):
            for o, k in ((qt.sigmax(), 1), (qt.sigmay(), 1), (qt.sigmaz(), 0.5)):
                H += k * on(o, i, dims) * on(o, i + 1, dims)
        psi = qt.tensor([qt.basis(2, i % 2) for i in range(8)])
        c = [0.05**0.5 * on(qt.destroy(2), i, dims) for i in range(8)]
        if job == "chain8":
            return me(H, psi, [0, 5], c)

        def solve(o):
            o = {**o, "progress_bar": False, "store_final_state": True}
            return [qt.mcsolve(H, psi, [0, 5], c, ntraj=SHOTS, options=o, seeds=0).average_final_state.full()]

        return 256, solve, [dict(method=m, map=p) for m in ("vern7", "adams") for p in ("serial", "parallel")], None
    if job == "steady":
        dims = [100, 2]
        a, s = on(qt.destroy(100), 0, dims), on(qt.destroy(2), 1, dims)
        H = a.dag() * s + a * s.dag() + 0.5 * (a + a.dag())
        c = [0.5**0.5 * a, 0.1**0.5 * s]
        return 200, lambda o: [qt.steadystate(H, c, **o).full()], [dict(method=m) for m in ("direct", "power")], {}
    if job == "sweep100":
        return 100, lambda o: qt.parallel_map(sweep_one, SWEEP, task_kwargs=dict(o=o)), ME, TIGHT
    raise SystemExit(f"no job {job}")


def sweep_one(x, o):
    import qutip as qt

    dims = [50, 2]
    a, s = qt.destroy(50) & qt.qeye(2), qt.qeye(50) & qt.destroy(2)
    H = x * (a.dag() * a + s.dag() * s) + 0.5 * (a.dag() * s + a * s.dag()) + 0.3 * (a + a.dag())
    psi = qt.tensor([qt.basis(d, 0) for d in dims])
    o = {**o, "progress_bar": False}
    return qt.mesolve(H, qt.ket2dm(psi), [0, 10], [0.2**0.5 * a, 0.05**0.5 * s], options=o).final_state.full()


ME = [dict(method=m, matrix_form=f) for m in ("adams", "vern7", "bdf") for f in (False, True)]
TIGHT = dict(method="vern9", atol=1e-12, rtol=1e-10, nsteps=10**8)
LADDER = [dict(rtol=r, atol=r / 100, nsteps=10**8) for r in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8)]


def qutip_ref(job):  # the answer key: QuTiP at tight settings
    D, solve, tries, tight = qutip_job(job)
    os.makedirs(f"{HERE}/ref", exist_ok=True)
    np.savez_compressed(f"{HERE}/ref/{job}.npz", *map(lowrank, solve(tight)))
    return {}


def qutip_side(job):
    """Each way of running, from loose to tight until it is within tol; then the fastest, best of REPEAT."""
    D, solve, tries, tight = qutip_job(job)
    want, base, tried = ref(job), rss(), []
    ladder = LADDER if tries is ME else [{}]
    for o in tries:
        for step in ladder:
            try:
                s, got = timed(lambda: solve({**o, **step}))
                tried.append((s, max(map(dist, got, want)), {**o, **step}))
            except Exception as e:  # a setting QuTiP cannot run is left out, and said
                tried.append((None, None, {**o, **step, "error": str(e)[:80]}))
                break
            if tried[-1][1] <= tol(job):
                break
    ok = [x for x in tried if x[1] is not None and (x[1] <= tol(job) or job == "jump500")]
    s, d, o = min(ok, key=lambda x: x[0])
    s = min([s] + [timed(lambda: solve(o))[0] for _ in range(REPEAT - 1)])
    return dict(D=D, s=s, dist=d, mb=(peak() - base) / 1e6, setting=o, tried=tried)


# ---------------------------------------------------------------- qlay


def qlay_job(job):
    """(parts in the answer key's order, their sizes, runs in the batch, run() -> final states)"""
    from functools import reduce

    import qlay as q

    kw, job = dict(tol=tol(job), device="cpu"), job.partition("@")[0]
    if job.startswith("cat"):
        N, c = int(job[3:]), q.mode()
        H, cat = -0.5 * c.a.dag**2 * c.a**2, c.coherent(2) + c.coherent(-2)
        return [c], [N], 1, lambda: [q.run(H, [0, 2], start=cat, noise=c.loss(0.1), dim=N, **kw).last]
    if job == "modes2q":
        a, b, s = q.mode(), q.mode(), q.qubit()
        H = a.n + 1.2 * b.n + 1.1 * s.n + 0.1 * (a.a.dag * s.a + a.a * s.a.dag + b.a.dag * s.a + b.a * s.a.dag)
        H = H + 0.2 * (a.a + a.a.dag) * q.cos(q.t) + 0.2 * (b.a + b.a.dag) * q.cos(1.2 * q.t)
        noise = [a.loss(0.05), b.loss(0.05), s.loss(0.02)]
        # its 15 levels hold 1e-6 of the chance at the top, which check rejects. QuTiP is cut at 15 too, so both
        # sides solve the same cut problem
        kw.update(check=False)
        return [a, b, s], [15, 15, 2], 1, lambda: [q.run(H, [0, 20], noise=noise, dim=15, **kw).last]
    if job == "transmon":
        (E, Q), T, c = transmon(), q.qudit(5), q.mode()
        n = q.op(Q, T)
        H = q.op(E, T) + 7 * c.n + 0.1 * n * (c.a + c.a.dag) + 0.05 * n * q.cos(6 * q.t)
        noise = [c.loss(0.01), T.loss(0.005)]
        return [T, c], [5, 30], 1, lambda: [q.run(H, [0, 20], noise=noise, dim=30, **kw).last]
    if job in ("chain8", "jump500"):
        A = [q.qubit() for _ in range(8)]
        H = sum(A[i].x * A[i + 1].x + A[i].y * A[i + 1].y + 0.5 * A[i].z * A[i + 1].z for i in range(7))
        start, noise = reduce(lambda x, y: x * y, [A[i].ket(i % 2) for i in range(8)]), [x.loss(0.05) for x in A]
        if job == "jump500":
            kw.update(method="jump", shots=SHOTS, seed=0)
        return A, [2] * 8, 1, lambda: [q.run(H, [0, 5], start=start, noise=noise, **kw).last]
    if job == "steady":
        c, s = q.mode(), q.qubit()
        H = c.a.dag * s.a + c.a * s.a.dag + 0.5 * (c.a + c.a.dag)
        return [c, s], [100, 2], 1, lambda: [q.steady(H, [c.loss(0.5), s.loss(0.1)], tol=kw["tol"], dim=100)]
    if job == "sweep100":
        c, s = q.mode(), q.qubit()
        H = (c.n + s.n) * q.sweep(SWEEP) + 0.5 * (c.a.dag * s.a + c.a * s.a.dag) + 0.3 * (c.a + c.a.dag)

        def f():
            r = q.run(H, [0, 10], noise=[c.loss(0.2), s.loss(0.05)], dim=50, **kw)
            return [r[i].last for i in range(len(SWEEP))]

        return [c, s], [50, 2], len(SWEEP), f
    raise SystemExit(f"no job {job}")


def rho(state, parts, dims):  # its density matrix, in the answer key's order of parts and sizes
    v = state.v.reshape(*state.dims, -1).transpose(*[list(state.parts).index(p) for p in parts], len(parts))
    v = np.pad(v, [(0, d - n) for d, n in zip(dims, v.shape)] + [(0, 0)]).reshape(int(np.prod(dims)), -1)
    return v @ v.conj().T


def qlay_side(job):
    import qlay as q

    A = q.qubit()
    q.run(A.x, [0, 1], noise=A.loss(0.1), device="cpu")  # load the core and start its threads
    parts, dims, batch, f = qlay_job(job)
    base = rss()
    s, got = timed(f)
    s = min([s] + [timed(f)[0] for _ in range(REPEAT - 1)])
    D, mem = int(np.prod(dims)), peak() - base
    d = max(dist(rho(x, parts, dims), y) for x, y in zip(got, ref(job)))
    return dict(D=D, s=s, dist=d, mb=mem / 1e6, copies=mem / (16 * D * D * batch))


# ---------------------------------------------------------------- the table


def table(jobs, key):
    print("Load average (1, 5, 15 min): %.1f %.1f %.1f. Quiet is under 1." % os.getloadavg())
    print(
        f"qlay against QuTiP, CPU against CPU, tol {TOL} or after @. Time: best of {REPEAT}. Distance: trace distance"
    )
    print(
        "to QuTiP at tight settings. Copies: qlay's peak memory over one density matrix per run. Under 100 MB is fine."
    )
    head = "job", "D", "QuTiP s", "qlay s", "faster", "QuTiP dist", "qlay dist", "QuTiP MB", "qlay MB", "copies"
    print(("{:13}" + "{:>11}" * 9 + "  {}").format(*head, "verdict  (QuTiP setting)"))
    bad = 0
    for job in jobs:
        k, m = key.get(job, {"error": "not recorded, run: python bench/run.py qutip " + job}), child("qlay", job)
        if "error" in k or "error" in m:
            print(f"{job:13}  FAIL  {k.get('error') or m.get('error')}")
            bad = 1
            continue
        slow = m["D"] >= 100 and m["s"] > k["s"]
        big = m["mb"] > 100 and (m["mb"] > k["mb"] or job != "steady" and m["copies"] > 10)
        why = [
            w for w, x in [("slower", slow), ("memory", big), ("tol", job != "jump500" and m["dist"] > tol(job))] if x
        ]
        bad |= bool(why)
        nums = m["D"], k["s"], m["s"], k["s"] / m["s"], k["dist"], m["dist"], k["mb"], m["mb"], m["copies"]
        how = " ".join(f"{a}={b}" for a, b in k["setting"].items() if a not in ("atol", "nsteps"))
        print(
            ("{:13}{:>11}" + "{:>11.3g}" * 8 + "  {}  ({})").format(
                job, *nums, "FAIL " + ", ".join(why) if why else "ok", how
            )
        )
    return bad


# ---------------------------------------------------------------- main


def child(*args):  # one job in a fresh process: its peak memory is its own
    p = subprocess.run([sys.executable, __file__, "one", *args], capture_output=True, text=True)
    if p.returncode:
        return {"error": (p.stderr.strip().splitlines() or ["?"])[-1]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def main(args):
    if args[:1] == ["one"]:
        print(json.dumps({"ref": qutip_ref, "qutip": qutip_side, "qlay": qlay_side}[args[1]](args[2])))
        return 0
    path = f"{HERE}/qutip.json"
    key = json.load(open(path)) if os.path.exists(path) else {}
    if args[:1] == ["qutip"]:
        for job in args[1:] or JOBS:
            if base(job) == job:
                print(job, "answer key", child("ref", job), flush=True)
            key[job] = child("qutip", job)
            print(job, {k: v for k, v in key[job].items() if k != "tried"}, flush=True)
            with open(path, "w") as f:
                json.dump(key, f, indent=1)
        return 0
    return table(args or JOBS, key)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
