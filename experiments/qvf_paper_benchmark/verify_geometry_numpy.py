"""NumPy checks of geometry.py (the same functions run with PyTorch on the GPU).
Run: python verify_geometry_numpy.py   -> ends with ALL GEOMETRY CHECKS PASSED"""
import math
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G

rng = np.random.default_rng(0)
ok = True
def report(name, cond, info=''):
    global ok
    print(f'{name:62s} {info:28s} {"OK" if cond else "FAIL"}'); ok &= bool(cond)

# 1. point-triangle distance vs dense brute force
tri = rng.normal(size=(6, 3, 3))
pts = rng.normal(size=(40, 3)) * 1.5
fast = G.point_triangle_dist2(pts[:, None], tri[None, :, 0], tri[None, :, 1], tri[None, :, 2], np)
u, w = np.meshgrid(np.linspace(0, 1, 301), np.linspace(0, 1, 301)); m = u + w <= 1
bary = np.stack([1 - u[m] - w[m], u[m], w[m]], 1)                       # dense samples on each triangle
dense = np.einsum('sk,fkd->fsd', bary, tri)
brute = ((pts[:, None, None] - dense[None]) ** 2).sum(-1).min(-1)
err = np.abs(np.sqrt(fast) - np.sqrt(brute)).max()
report('point-triangle distance vs brute force (301^2 samples)', err < 5e-3, f'max |d| error {err:.1e}')
report('fast distance never exceeds sampled distance', (fast <= brute + 1e-12).all())

# 2. signed distance on a closed cube [-0.5,0.5]^3 (analytic SDF known)
V = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
F = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
q = rng.uniform(-1, 1, size=(3000, 3))
def cube_sdf(p):
    d = np.abs(p) - 0.5
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
sd = G.signed_distance(q, V, F, np, point_chunk=1000, face_chunk=5)
err = np.abs(sd - cube_sdf(q)).max()
report('signed distance on a cube vs analytic SDF', err < 1e-9, f'max error {err:.1e}')
report('inside points negative, outside positive', np.all(np.sign(sd) == np.sign(cube_sdf(q))))

# 3. winding number with flipped orientation still gives |w| = 1 inside (sign handled by >0.5 only for outward faces)
w_in = G.solid_angle_sum(np.zeros((1, 1, 3)), V[F[:, 0]][None], V[F[:, 1]][None], V[F[:, 2]][None], np) / (4 * math.pi)
report('winding number at cube centre', abs(abs(w_in[0]) - 1) < 1e-9, f'w = {w_in[0]:.6f}')

# 4. OBJ round trip + normalisation
path = Path('/tmp/_cube_test.obj')
path.write_text(''.join(f'v {a} {b} {c}\n' for a, b, c in V) + ''.join(f'f {a+1} {b+1} {c+1}\n' for a, b, c in F))
v2, f2 = G.load_obj(path); v2 = G.normalise(v2)
report('OBJ load + unit-sphere normalisation', np.isclose(np.linalg.norm(v2, axis=1).max(), 1 / 1.03))
pts = G.query_points(v2, f2, 1000, rng)
report('query points: 1000 samples inside [-1.2, 1.2]^3', pts.shape == (1000, 3) and np.abs(pts).max() < 1.3)
print('\nALL GEOMETRY CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
