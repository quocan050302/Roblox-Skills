"""Pure-NumPy look_at helper extracted from alexderbin/sketch3d-blender components/camera/api.py (MIT)."""
import numpy as np

def look_at(pos, target):
    p = np.asarray(pos, float); t = np.asarray(target, float)
    f = t - p; f /= max(float(np.linalg.norm(f)), 1e-12)
    r = np.cross(f, [0.0, 0.0, 1.0]); nr = float(np.linalg.norm(r))
    if nr < 1e-9:
        r = np.array([1.0, 0.0, 0.0])
    else:
        r /= nr
    u = np.cross(r, f)
    M = np.eye(4, dtype=float)
    M[:3, 0] = r; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = p
    return M.tolist()
