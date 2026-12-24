"""Checks for circle_unimodality.tex. Thresholds are fixed below; exit code 1 if any check fails."""
import sys, random
from fractions import Fraction as Fr
import numpy as np
bad = 0
def rep(name, ok, info=""):
    global bad; bad += (not ok); print(("PASS " if ok else "FAIL ") + name, info); sys.stdout.flush()
rng = np.random.default_rng(20261222); random.seed(5)

# 1. identity (eq:g) in exact rational arithmetic
ok = True
for _ in range(300):
    t = Fr(random.randint(1, 98), 99); w = Fr(random.randint(1, 200), 200); u = Fr(random.randint(1, 900), 300)
    if w*w <= t: continue
    h = w*w-t; Y = (u*u-t)/h; e = u-t; d = u-w
    g = t-e*e/(1-t)+2*e*w-w*w*Y*(2-Y)
    ok &= g == t*(1-w)/(1-t)*(1-2*t+2*u-w)+d*d*(w*w*(u+w)**2/h**2-1/(1-t))
rep("identity eq:g exact", ok)

# 2. Proposition dual with the explicit c, both signs of kappa
N = 3_000_000
def dual(N):
    T = np.pi/2/(1+np.exp(rng.normal(0, 3, N))); A = np.pi/2/(1+np.exp(rng.normal(0, 3, N)))
    near = rng.random(N) < .3; A = np.where(near, np.clip(T*(1+rng.normal(0, .1, N)), 1e-9, np.pi/2-1e-9), A)
    t = np.sin(T)**2; t1 = np.cos(T)**2; sg = np.where(rng.random(N) < .5, 1, -1)
    kap = sg*np.where(sg > 0, t, t1)*np.exp(rng.normal(0, 3, N))
    pos = sg > 0
    c = np.where(pos, (np.sqrt(np.abs(t+kap))-t), -(np.sqrt(np.abs(t1-kap))-t1))/np.sqrt(t*t1)
    X = kap/(np.sin(A-T)*np.sin(A+T)); L = np.log(np.abs(np.sin(A+T)/np.sin(A-T)))
    sig = np.where(A < T, -2*A, np.pi-2*A)
    a, b, r = (1-c*c)*L, 2*c*sig, 2*np.sin(2*A)/np.sin(2*T)*(2*X-X*X)
    return (a+b-r)/(np.abs(a)+np.abs(b)+np.abs(r)), T, A, kap, c
m, T, A, kap, c = dual(N); j = np.nanargmin(m)
rep("dual inequality eq:D2", m[j] > -1e-9, "min rel %.2e at T=%.4g A=%.4g kappa=%.4g c=%.4g" % (m[j], T[j], A[j], kap[j], c[j]))

# 3. the inequalities of the case e^2>t(1-t)
t = 1/(1+np.exp(rng.normal(0, 3, N))); w = np.sqrt(t+(1-t)*rng.random(N)**rng.choice([.3, 1, 3], N)); s0 = np.sqrt(t*(1-t)); u0 = t+s0
u = u0+np.where(rng.random(N) < .5, (np.maximum(w-u0, 0))*rng.random(N), np.exp(rng.normal(-1, 2, N)))
h = w*w-t; good = (h > 1e-9) & (1-w > 1e-9); Y = (u*u-t)/h; y2 = t*(1-w*w)/((1-t)*w*w); Lam = (1-2*t+2*u-w)/(1+w)
third = (u-w)**2/w**2*(w*w*(u+w)**2/h**2-1/(1-t)); F = y2*(Lam-Y/3)+third
F = np.where(good, F/(y2*(np.abs(Lam)+Y)+np.abs(third)), 9); j = np.argmin(F)
rep("eq:final", F[j] > -1e-9, "min rel %.2e t=%.4g w=%.4g u=%.4g" % (F[j], t[j], w[j], u[j]))
a_ = good & (u <= w); rep("case (a) Lambda>=Y/3", (Lam-Y/3)[a_].min() > -1e-12, "n=%d min %.3g" % (a_.sum(), (Lam-Y/3)[a_].min()))
b_ = good & (u > w); q = (Lam+.75*(Y-1)**2-Y/3)[b_]; rep("case (b)", q.min() > 0 and (third-.75*(Y-1)**2)[b_ & (Y < 1e3)].min() > -1e-6, "n=%d min %.3g" % (b_.sum(), q.min()))
y = np.linspace(1e-3, .999999, 200000); rep("artanh bound", (y*y/3/(1-y*y)-(np.arctanh(y)/y-1)).min() > -1e-12)

# 4. J >= 0 inside the disc, with controls
def tr(z, a, wt):                                   # arcs a>0, weights wt; the missing mass is Haar
    Z = z[:, None]; e = np.exp(1j*a)
    d = Z*(2j*np.sin(a))/(1-Z*np.conj(e))
    ex = np.where(np.abs(d) < 1e-5, -d-d*d/2-d**3/3, np.log((1-Z*e)/(1-Z*np.conj(e))))
    return (wt*1j/(2*a)*ex).sum(1), (wt*np.sinc(a/np.pi)/(Z+1/Z-2*np.cos(a))).sum(1)
def Jrel(z, psi, S):
    lam = np.log(np.abs(z))/np.log(np.abs(psi/(1+psi))); p = lam*(1/(psi*(1+psi))).imag; q = -(1/S).imag
    return (p+q)/(np.abs(p)+np.abs(q))
best = 9
for k in (1, 2, 3, 5):
    n = 400000; z = np.exp(-np.exp(rng.normal(-1, 1.5, n))+1j*np.pi/(1+np.exp(rng.normal(0, 1.5, n))))
    a = np.pi/(1+np.exp(rng.normal(0, 1.5, (n, k)))); a = np.clip(a, 1e-2, np.pi-1e-4); wt = np.exp(rng.normal(0, 2, (n, k))); wt /= wt.sum(1, keepdims=True)
    best = min(best, np.nanmin(Jrel(z, *tr(z, a, wt))))
rep("J>=0 inside", best > -1e-9, "min rel %.2e" % best)
z = np.exp(-np.exp(rng.normal(-1, 1.5, 100000))+1j*np.pi*rng.random(100000)); al = 1.0
S2 = .5*(z*np.exp(1j*al)/(1-z*np.exp(1j*al))**2+z*np.exp(-1j*al)/(1-z*np.exp(-1j*al))**2); P2 = .5*(z*np.exp(1j*al)/(1-z*np.exp(1j*al))+z*np.exp(-1j*al)/(1-z*np.exp(-1j*al)))
rep("control: two-point law violates J>=0", np.nanmin(Jrel(z, P2, S2)) < -.1, "min rel %.2g" % np.nanmin(Jrel(z, P2, S2)))

# 5. end to end: density of mu x mu at radius .999, omega^2 = z eta(omega) by damped iteration
def dens(psif, r=.999, n=1500):
    th = np.linspace(.002, np.pi-.002, n); z = r*np.exp(1j*th); om = z.copy()*.9
    for _ in range(20000):
        p = psif(om); ph = p/(1+p)/om; new = z*ph      # omega = z * eta(omega)/omega
        if np.max(np.abs(new-om)) < 1e-14: break
        om = .5*om+.5*new
    p = psif(om); return th, 1+2*p.real, np.max(np.abs(om*om-z*p/(1+p)))
worst = -9
for a, wt in (([.05, 2.5], [.5, .5]), ([.3], [1.]), ([1.5], [1.]), ([2.9], [1.]), ([.01, .5, 3.0], [.2, .3, .5]), ([.2, 3.1], [.1, .9])):
    a = np.array(a); wt = np.array(wt); th, f, res = dens(lambda o: tr(o, a, wt)[0])
    inc = np.max(np.diff(f))/f.max(); worst = max(worst, inc); print("   arcs", a, "residual %.1e max increase %.2e f(0+)=%.4g f(pi)=%.4g" % (res, inc, f[0], f[-1]))
rep("mu x mu non-increasing", worst < 1e-10)
E = np.exp(1j*al); th, f, res = dens(lambda o: .5*(o*E/(1-o*E)+o/E/(1-o/E)))
rep("control: two-point square not unimodal", np.max(np.diff(f))/f.max() > 1e-4, "increase %.2e residual %.1e" % (np.max(np.diff(f))/f.max(), res))
print("FAILED" if bad else "ALL PASS"); sys.exit(bool(bad))
