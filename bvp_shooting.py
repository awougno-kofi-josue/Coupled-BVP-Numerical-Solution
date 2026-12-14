"""
Project 3 - Coupled BVP:   u'' + k v = 0,  v'' - k u = 0,  0<x<1   (k = 1 in the project)
u(0)=0, u(1)=1, v(0)=1, v(1)=0.
Multiple-parameter shooting (unknown slopes s1=u'(0), s2=v'(0)) with RK4 + Newton,
compared with the exact solution (z=u+iv), finite differences and SciPy solve_bvp (BVP4C equivalent).
Python 3, NumPy, SciPy, Matplotlib.
"""
import json, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
from scipy.integrate import solve_bvp

# ---------------- model ----------------
def F(x, y, k=1.0):                     # y = [u, u', v, v']
    return np.array([y[1], -k * y[2], y[3], k * y[0]])

def rk4(y0, N, k=1.0, keep=False):
    h = 1.0 / N
    y = np.array(y0, float); traj = [y.copy()]
    x = 0.0
    for _ in range(N):
        k1 = F(x, y, k); k2 = F(x + h/2, y + h/2*k1, k); k3 = F(x + h/2, y + h/2*k2, k); k4 = F(x + h, y + h*k3, k)
        y = y + h/6*(k1 + 2*k2 + 2*k3 + k4); x += h
        if keep: traj.append(y.copy())
    return np.array(traj) if keep else y

def residual(s, N, k=1.0):
    y1 = rk4([0.0, s[0], 1.0, s[1]], N, k)
    return np.array([y1[0] - 1.0, y1[2] - 0.0])

def jacobian_fd(s, N, k=1.0, d=1e-6):
    J = np.zeros((2, 2)); R0 = residual(s, N, k)
    for j in range(2):
        sp = np.array(s, float); sp[j] += d
        J[:, j] = (residual(sp, N, k) - R0) / d
    return J

def newton_shoot(N, k=1.0, s0=(0.0, 0.0), tol=1e-12, maxit=15, hist=False):
    s = np.array(s0, float); H = []
    for it in range(maxit):
        R = residual(s, N, k); H.append((it, s.copy(), float(np.linalg.norm(R, np.inf))))
        if np.linalg.norm(R, np.inf) < tol: break
        s = s - np.linalg.solve(jacobian_fd(s, N, k), R)
    return (s, H) if hist else s

def exact(x, k=1.0):
    lam = np.sqrt(1j * k)
    z = (1j*np.sinh(lam*(1 - x)) + np.sinh(lam*x)) / np.sinh(lam)
    dz = lam*(-1j*np.cosh(lam*(1 - x)) + np.cosh(lam*x)) / np.sinh(lam)
    return z.real, z.imag, dz.real, dz.imag     # u, v, u', v'

def fd_solve(N, k=1.0):
    h = 1.0 / N; n = N - 1
    L = (np.diag(-2*np.ones(n)) + np.diag(np.ones(n-1), 1) + np.diag(np.ones(n-1), -1)) / h**2
    A = np.block([[L, k*np.eye(n)], [-k*np.eye(n), L]])
    b = np.zeros(2*n); b[n-1] -= 1.0/h**2 * 1.0         # u(1)=1 enters eq. for u_{N-1}
    b[n] -= 1.0/h**2 * 1.0                               # v(0)=1 enters eq. for v_1
    sol = np.linalg.solve(A, b)
    u = np.concatenate([[0.0], sol[:n], [1.0]]); v = np.concatenate([[1.0], sol[n:], [0.0]])
    return u, v

def bvp4c_like(k=1.0, tol=1e-8, nodes=21):
    x = np.linspace(0, 1, nodes)
    fun = lambda x, y: np.vstack([y[1], -k*y[2], y[3], k*y[0]])
    bc = lambda ya, yb: np.array([ya[0], ya[2] - 1.0, yb[0] - 1.0, yb[2]])
    sol = solve_bvp(fun, bc, x, np.zeros((4, nodes)), tol=tol, max_nodes=100000)
    return sol

out = {}
BLUE = "#1B7A3C"; LIME = "#7CB518"; TEAL = "#0B6E6E"; ORG = "#E07B00"; RED = "#C0392B"; GRY = "#555555"
plt.rcParams.update({"font.size": 13, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "lines.linewidth": 2.2})

# ---------- base solution ----------
N0 = 40
s, H = newton_shoot(N0, hist=True)
out["newton_hist"] = [(it, sv.tolist(), r) for it, sv, r in H]
out["slopes_N40"] = s.tolist()
ue, ve, due, dve = exact(np.array([0.0]))
out["slopes_exact"] = [float(due[0]), float(dve[0])]
fs = fsolve(lambda q: residual(q, N0), [0.0, 0.0], xtol=1e-14, full_output=True)
out["fsolve_slopes"] = fs[0].tolist(); out["fsolve_nfev"] = int(fs[1]["nfev"])
J0 = jacobian_fd(s, N0); out["J"] = J0.tolist(); out["detJ"] = float(np.linalg.det(J0)); out["condJ"] = float(np.linalg.cond(J0))
R_first = residual(np.zeros(2), N0); out["R_initial_guess"] = R_first.tolist()
# check linearity: affine map -> Newton converges in one step
x = np.linspace(0, 1, N0 + 1)
traj = rk4([0, s[0], 1, s[1]], N0, keep=True)
uex, vex, _, _ = exact(x)
out["err_N40_u"] = float(np.max(np.abs(traj[:, 0] - uex))); out["err_N40_v"] = float(np.max(np.abs(traj[:, 2] - vex)))
out["range"] = dict(umax=float(uex.max()), vmin=float(vex.min()), vmax=float(vex.max()), umin=float(uex.min()))

# ---------- figure: trial shots ----------
xf = np.linspace(0, 1, 401); uf, vf, _, _ = exact(xf)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
trials = [((0.0, 0.0), ORG, "trial $s=(0,0)$"), ((2.0, -2.0), TEAL, "trial $s=(2,-2)$"), (tuple(s), BLUE, "solution")]
for (sv, c, lab) in trials:
    tr = rk4([0, sv[0], 1, sv[1]], 200, keep=True); xx = np.linspace(0, 1, 201)
    axs[0].plot(xx, tr[:, 0], color=c, label=lab); axs[1].plot(xx, tr[:, 2], color=c)
axs[0].plot([1], [1], "k*", ms=13, label="target"); axs[1].plot([1], [0], "k*", ms=13)
axs[0].set_title(r"$u(x;s)$"); axs[1].set_title(r"$v(x;s)$")
for a in axs: a.set_xlabel("$x$")
axs[0].legend(fontsize=11); axs[0].set_ylim(-1.2, 2.4); axs[1].set_ylim(-1.2, 2.4)
fig.tight_layout(); fig.savefig("figs/fig_shots.png", dpi=200); plt.close(fig)

# ---------- figure: solution ----------
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(xf, uf, color=BLUE, label="$u(x)$ exact"); ax.plot(xf, vf, color=ORG, label="$v(x)$ exact")
ax.plot(x[::2], traj[::2, 0], "o", color=BLUE, mfc="none", ms=7, label="shooting RK4 ($N=40$)")
ax.plot(x[::2], traj[::2, 2], "s", color=ORG, mfc="none", ms=7)
ax.set_xlabel("$x$"); ax.legend(); fig.tight_layout(); fig.savefig("figs/fig_solution.png", dpi=200); plt.close(fig)

# ---------- values table at x=0.25,0.5,0.75 ----------
uF, vF = fd_solve(N0)
sol = bvp4c_like(); xs = np.array([0.25, 0.5, 0.75]); yb = sol.sol(xs)
rows = {}
for xi in xs:
    i = int(round(xi * N0)); ue1, ve1, _, _ = exact(np.array([xi]))
    rows[str(xi)] = dict(exact=[float(ue1[0]), float(ve1[0])], shoot=[float(traj[i, 0]), float(traj[i, 2])],
                         fd=[float(uF[i]), float(vF[i])], bvp=[float(yb[0][list(xs).index(xi)]), float(yb[2][list(xs).index(xi)])])
out["values"] = rows
xx_ = np.linspace(0, 1, 2001); ub, vb = sol.sol(xx_)[0], sol.sol(xx_)[2]; ue2, ve2, _, _ = exact(xx_)
out["bvp_nodes"] = int(sol.x.size); out["bvp_err"] = float(max(np.max(np.abs(ub-ue2)), np.max(np.abs(vb-ve2)))); out["bvp_rms_res"] = float(np.max(sol.rms_residuals))

# ---------- mesh refinement ----------
Ns = [10, 20, 40, 80, 160, 320]
E = {"shoot": [], "fd": []}; Eu = {"shoot": [], "fd": []}; Ev = {"shoot": [], "fd": []}; sl_err = []; sl_vals = []; iters = []; tim = {"shoot": [], "fd": []}
perr = {}
for N in Ns:
    xN = np.linspace(0, 1, N + 1); ue_, ve_, due_, dve_ = exact(xN)
    t0 = time.perf_counter(); sN, HN = newton_shoot(N, hist=True); tim["shoot"].append(time.perf_counter() - t0); iters.append(len(HN) - 1)
    trN = rk4([0, sN[0], 1, sN[1]], N, keep=True)
    eu = np.max(np.abs(trN[:, 0] - ue_)); ev = np.max(np.abs(trN[:, 2] - ve_)); E["shoot"].append(float(max(eu, ev))); Eu["shoot"].append(float(eu)); Ev["shoot"].append(float(ev))
    sl_vals.append(sN.tolist()); sl_err.append(float(np.max(np.abs(sN - np.array([due_[0], dve_[0]])))))
    t0 = time.perf_counter(); uN, vN = fd_solve(N); tim["fd"].append(time.perf_counter() - t0)
    eu = np.max(np.abs(uN - ue_)); ev = np.max(np.abs(vN - ve_)); E["fd"].append(float(max(eu, ev))); Eu["fd"].append(float(eu)); Ev["fd"].append(float(ev))
out["Ns"] = Ns; out["E"] = E; out["Eu"] = Eu; out["Ev"] = Ev; out["slope_err"] = sl_err; out["slopes_by_N"] = sl_vals; out["newton_iters"] = iters; out["time"] = tim
ordr = lambda e: [float(np.log2(e[i]/e[i+1])) for i in range(len(e)-1)]
out["order_shoot"] = ordr(E["shoot"]); out["order_fd"] = ordr(E["fd"]); out["order_slope"] = ordr(sl_err)

# Richardson-style order estimate WITHOUT exact solution (u(0.5) differences)
mid = [rk4([0, sv[0], 1, sv[1]], N, keep=True)[N//2, 0] for sv, N in zip(sl_vals, Ns)]
d = [abs(mid[i] - mid[i+1]) for i in range(len(mid)-1)]
out["mid_u"] = [float(m) for m in mid]
out["order_richardson"] = [float(np.log2(d[i]/d[i+1])) for i in range(len(d)-1)]

# figure: pointwise error for N=20,40,80
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for N, c in zip([20, 40, 80], [ORG, TEAL, BLUE]):
    sN = newton_shoot(N); trN = rk4([0, sN[0], 1, sN[1]], N, keep=True); xN = np.linspace(0, 1, N + 1); ue_, ve_, _, _ = exact(xN)
    axs[0].semilogy(xN, np.abs(trN[:, 0] - ue_) + 1e-18, "o-", ms=4, color=c, label=f"$N={N}$")
    axs[1].semilogy(xN, np.abs(trN[:, 2] - ve_) + 1e-18, "o-", ms=4, color=c)
axs[0].set_title(r"$|u_{\rm shoot}-u_{\rm exact}|$"); axs[1].set_title(r"$|v_{\rm shoot}-v_{\rm exact}|$")
for a in axs: a.set_xlabel("$x$")
axs[0].legend(); axs[0].set_ylabel("absolute error"); fig.tight_layout(); fig.savefig("figs/fig_mesh.png", dpi=200); plt.close(fig)

# figure: convergence
h = 1.0 / np.array(Ns)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.loglog(h, E["shoot"], "o-", color=BLUE, label=f"shooting + RK4 (order $\\approx$ {out['order_shoot'][-1]:.2f})")
ax.loglog(h, E["fd"], "s-", color=ORG, label=f"finite differences (order $\\approx$ {out['order_fd'][-1]:.2f})")
ax.loglog(h, 0.4*h**2, "k--", alpha=.5, label=r"$O(h^2)$"); ax.loglog(h, 0.02*h**4, "k-.", alpha=.5, label=r"$O(h^4)$")
ax.set_xlabel("step size $h=1/N$"); ax.set_ylabel(r"max error on $[0,1]$"); ax.legend(fontsize=11)
fig.tight_layout(); fig.savefig("figs/fig_convergence.png", dpi=200); plt.close(fig)

# figure: method comparison at N=40 (error vs x)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
xN = np.linspace(0, 1, 41); ue_, ve_, _, _ = exact(xN); ub_, vb_ = sol.sol(xN)[0], sol.sol(xN)[2]
axs[0].semilogy(xN, np.abs(traj[:, 0] - ue_) + 1e-18, "o-", ms=4, color=BLUE, label="shooting RK4")
axs[0].semilogy(xN, np.abs(uF - ue_) + 1e-18, "s-", ms=4, color=ORG, label="finite differences")
axs[0].semilogy(xN, np.abs(ub_ - ue_) + 1e-18, "^-", ms=4, color=TEAL, label="solve_bvp (BVP4C-type)")
axs[1].semilogy(xN, np.abs(traj[:, 2] - ve_) + 1e-18, "o-", ms=4, color=BLUE)
axs[1].semilogy(xN, np.abs(vF - ve_) + 1e-18, "s-", ms=4, color=ORG)
axs[1].semilogy(xN, np.abs(vb_ - ve_) + 1e-18, "^-", ms=4, color=TEAL)
axs[0].set_title(r"error in $u$ ($N=40$)"); axs[1].set_title(r"error in $v$ ($N=40$)")
for a in axs: a.set_xlabel("$x$")
axs[0].set_ylabel("absolute error"); axs[0].legend(fontsize=10); axs[0].set_ylim(1e-14, 1e-2)
fig.tight_layout(); fig.savefig("figs/fig_methods.png", dpi=200); plt.close(fig)

# ---------- parameter study: coupling constant k ----------
ks = [0.5, 1.0, 2.0, 5.0, 10.0]
par = []
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
cols = plt.cm.YlGn(np.linspace(0.35, 1.0, len(ks)))
for kk, c in zip(ks, cols):
    sk = newton_shoot(80, k=kk); trk = rk4([0, sk[0], 1, sk[1]], 80, k=kk, keep=True); xk = np.linspace(0, 1, 81)
    ue_, ve_, due_, dve_ = exact(xk, kk)
    axs[0].plot(xk, trk[:, 0], color=c, label=f"$k={kk:g}$"); axs[1].plot(xk, trk[:, 2], color=c)
    par.append(dict(k=kk, s1=float(sk[0]), s2=float(sk[1]), umax=float(trk[:, 0].max()), vmin=float(trk[:, 2].min()),
                    u_mid=float(trk[40, 0]), v_mid=float(trk[40, 2]), err=float(max(np.max(np.abs(trk[:, 0]-ue_)), np.max(np.abs(trk[:, 2]-ve_)))),
                    growth=float(abs(np.cosh(np.sqrt(1j*kk)))), cond=float(np.linalg.cond(jacobian_fd(sk, 80, kk))), s1_ex=float(due_[0]), s2_ex=float(dve_[0])))
axs[0].set_title("$u(x)$"); axs[1].set_title("$v(x)$")
for a in axs: a.set_xlabel("$x$")
axs[0].legend(fontsize=10); fig.tight_layout(); fig.savefig("figs/fig_param.png", dpi=200); plt.close(fig)
out["param"] = par

# ---------- breakdown of shooting for large k: growth of the trial shots ----------
kg = np.array([1, 10, 50, 100, 200, 400, 800, 1200, 1600, 2000, 3000])
G, es, ef, condv = [], [], [], []
Nbig = 2000
for kk in kg:
    kk = float(kk)
    sk = newton_shoot(Nbig, k=kk, tol=1e-9, maxit=6)
    trk = rk4([0, sk[0], 1, sk[1]], Nbig, k=kk, keep=True); xk = np.linspace(0, 1, Nbig + 1)
    ue_, ve_, _, _ = exact(xk, kk); es.append(float(max(np.max(np.abs(trk[:, 0]-ue_)), np.max(np.abs(trk[:, 2]-ve_)))))
    # growth of a trial shot with zero slopes: |z(1)| = |cosh(lambda)| ~ e^{Re lambda}/2
    G.append(float(abs(np.cosh(np.sqrt(1j*kk)))))
    condv.append(float(np.linalg.cond(jacobian_fd(sk, Nbig, kk))))
    uF_, vF_ = fd_solve(Nbig, kk); ef.append(float(max(np.max(np.abs(uF_-ue_)), np.max(np.abs(vF_-ve_)))))
out["cond_k"] = dict(k=kg.tolist(), growth=G, cond=condv, err_shoot=es, err_fd=ef)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
axs[0].loglog(kg, G, "o-", color=BLUE); axs[0].set_xlabel("coupling $k$"); axs[0].set_ylabel(r"growth of a trial shot $|\cosh\lambda|$"); axs[0].set_title(r"growth $\approx e^{\sqrt{k/2}}/2$")
axs[1].loglog(kg, es, "o-", color=BLUE, label="shooting"); axs[1].loglog(kg, ef, "s-", color=ORG, label="finite differences")
axs[1].loglog(kg, 1.1e-16*np.array(G), "k:", label=r"$\varepsilon_{\rm mach}\times$ growth")
axs[1].set_xlabel("coupling $k$"); axs[1].set_ylabel("max error"); axs[1].set_title(f"accuracy ($N={Nbig}$)"); axs[1].legend(fontsize=10)
fig.tight_layout(); fig.savefig("figs/fig_cond.png", dpi=200); plt.close(fig)

json.dump(out, open("results.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("Eu", "Ev", "slopes_by_N")}, indent=1, default=float))
