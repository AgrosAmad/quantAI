"""NumPy check of the 7-qubit 3D spatial circuit in sdf_study.SpatialSDF (fast tensor simulation
vs explicit 128x128 gate matrices). The 2D superposition circuits are checked against
explicit 256x256 simulations in tests.py. Run: python verify_circuits_numpy.py"""
import numpy as np

rng = np.random.default_rng(1)
def unbind(x, ax): return [np.take(x, i, axis=ax) for i in range(x.shape[ax])]
def ry(s, t, w):
    t = np.asarray(t, float); c, sn = np.cos(t / 2), np.sin(t / 2)
    if t.ndim == 1:
        sh = (-1,) + (1,) * (s.ndim - 2); c, sn = c.reshape(sh), sn.reshape(sh)
    a0, a1 = unbind(s, w + 1); return np.stack((c * a0 - sn * a1, sn * a0 + c * a1), w + 1)
def cry(s, t, ctl, tgt):
    s0, s1 = unbind(s, ctl + 1); tt = tgt if tgt < ctl else tgt - 1
    return np.stack((s0, ry(s1, t, tt)), ctl + 1)
n, R, N = 7, 5, 4
pairs = [(0, i) for i in range(1, 7)]
f = rng.normal(size=(R, 4)); w = rng.normal(size=(n, R)); a = rng.normal(size=(N, n, R))
def block(r):
    st = np.eye(128).reshape(128, *[2] * n)
    for x, y in pairs:
        st = ry(st, f[r, 0], x); st = ry(st, f[r, 1], y); st = cry(st, f[r, 2], x, y); st = cry(st, f[r, 3], y, x)
    for q in range(n): st = ry(st, w[q, r], q)
    return st.reshape(128, 128)
state = np.full((N, 128), 1 / np.sqrt(128)).reshape(N, *[2] * n)
for r in range(R):
    for q in range(n): state = ry(state, a[:, q, r], q)
    state = (state.reshape(N, 128) @ block(r)).reshape(N, *[2] * n)
p = (state.reshape(N, 2, 64) ** 2).sum(-1); fast = p[:, 0] - p[:, 1]
I = np.eye(2)
def RY(t): c, s = np.cos(t / 2), np.sin(t / 2); return np.array([[c, -s], [s, c]])
def op1(U, q):
    m = np.array([[1.]])
    for k in range(n): m = np.kron(m, U if k == q else I)
    return m
def ctrl(U, c, t):
    P0, P1 = np.diag([1., 0]), np.diag([0, 1.]); A = B = np.array([[1.]])
    for k in range(n):
        A = np.kron(A, P0 if k == c else I); B = np.kron(B, P1 if k == c else (U if k == t else I))
    return A + B
Z0 = op1(np.diag([1., -1.]), 0)
err = 0
for i in range(N):
    psi = np.full(128, 1 / np.sqrt(128))
    for r in range(R):
        for q in range(n): psi = op1(RY(a[i, q, r]), q) @ psi
        for x, y in pairs:
            psi = op1(RY(f[r, 0]), x) @ psi; psi = op1(RY(f[r, 1]), y) @ psi
            psi = ctrl(RY(f[r, 2]), x, y) @ psi; psi = ctrl(RY(f[r, 3]), y, x) @ psi
        for q in range(n): psi = op1(RY(w[q, r]), q) @ psi
    err = max(err, abs(psi @ Z0 @ psi - fast[i]))
print(f'3D spatial circuit (7 qubits): fast vs explicit <Z_0>  max diff {err:.1e}  {"OK" if err < 1e-10 else "FAIL"}')
print('ALL CIRCUIT CHECKS PASSED' if err < 1e-10 else 'SOME CHECKS FAILED')
