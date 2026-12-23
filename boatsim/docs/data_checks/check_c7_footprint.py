"""C7: GoPro footprint underwater from consecutive boat frames + PPK GPS + echosounder depth.

Usage: python c7_measure.py OUT_PREFIX SESSION_DIR [SESSION_DIR ...]
Each SESSION_DIR holds pairs.csv and the frame JPEGs (from c7_fetch.py).

Model (flat seafloor, camera looking straight down behind a flat port):
  pixel u (from the image centre) -> air angle a = atan(|u| / f)
  -> water angle w = asin(sin(a) / n) (Snell) -> seafloor point g = tan(w) * u/|u|, in units of the
  camera height h. Between two frames 0.33 s apart the seafloor moves rigidly, so with the right f the
  points g2 and g1 differ by one similarity transform. f is chosen to make that fit best over all pairs.
  The shift of the point under the camera, |t| (units of h), and the GPS step |T| (m) give h = |T|/|t|.
  h is then compared with the echosounder depth d = -GPSAltitude: h = a*d + c.
Footprint: W = 2 h tan(asin(sin(atan(1920/f))/n)), H the same with 1080.
"""
import sys, os, glob
import numpy as np, pandas as pd, cv2
from scipy.optimize import minimize_scalar

N_WATER = 1.34
DOWN = 2            # match at 1920 x 1080
W_PX, H_PX = 3840, 2160


def load(p):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (im.shape[1] // DOWN, im.shape[0] // DOWN), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im)


sift = cv2.SIFT_create(nfeatures=6000)


def match(p1, p2):
    try:
        a, b = load(p1), load(p2)
    except Exception:
        return None
    k1, d1 = sift.detectAndCompute(a, None); k2, d2 = sift.detectAndCompute(b, None)
    if d1 is None or d2 is None: return None
    mm = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for m, n in (x for x in mm if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20: return None
    u1 = np.float32([k1[m.queryIdx].pt for m in good]); u2 = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(u1, u2, method=cv2.RANSAC, ransacReprojThreshold=12.0 / DOWN,
                                         maxIters=5000, confidence=0.999)
    if M is None: return None
    inl = inl.ravel().astype(bool)
    c = np.array([a.shape[1] / 2, a.shape[0] / 2])
    return (u1[inl] - c) * DOWN, (u2[inl] - c) * DOWN, len(good)   # full-res px from the centre


def to_ground(u, f):
    r = np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
    a = np.arctan(r / f); w = np.arcsin(np.sin(a) / N_WATER)
    return u / r * np.tan(w)


def sim_fit(g1, g2):
    """Least-squares similarity g2 ~ s R g1 + t (Umeyama). Returns s, angle, t, residuals."""
    m1, m2 = g1.mean(0), g2.mean(0); x, y = g1 - m1, g2 - m2
    U, S, Vt = np.linalg.svd(y.T @ x / len(x)); D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0: D[1, 1] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (x ** 2).sum(1).mean()
    t = m2 - s * R @ m1
    res = np.linalg.norm(g2 - (s * (R @ g1.T).T + t), axis=1)
    return s, np.arctan2(R[1, 0], R[0, 0]), t, res


def robust_fit(g1, g2, iters=3):
    keep = np.ones(len(g1), bool)
    for _ in range(iters):
        s, ang, t, res = sim_fit(g1[keep], g2[keep])
        _, _, _, rall = s, ang, t, np.linalg.norm(g2 - (s * (np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ g1.T).T + t), axis=1)
        keep = rall < 3 * np.median(rall) + 1e-6
    return sim_fit(g1[keep], g2[keep]) + (keep,)


def cost(f, pairs):
    """Mean over pairs of the residual RMS relative to the shift: dimensionless non-rigidity."""
    out = []
    for u1, u2 in pairs:
        g1, g2 = to_ground(u1, f), to_ground(u2, f)
        s, ang, t, res, keep = robust_fit(g1, g2)
        out.append(np.sqrt(np.mean(res ** 2)) / (np.linalg.norm(t) + 1e-9))
    return float(np.median(out))


def main(prefix, dirs):
    rows, pairs = [], []
    for d in dirs:
        sess = os.path.basename(d.rstrip('/'))
        P = pd.read_csv(f'{d}/pairs.csv')
        for _, r in P.iterrows():
            p1, p2 = f'{d}/{r.f1}', f'{d}/{r.f2}'
            if not (os.path.exists(p1) and os.path.exists(p2)): continue
            m = match(p1, p2)
            if m is None or len(m[0]) < 40:
                print('  skip', r.f1, None if m is None else len(m[0])); continue
            u1, u2, ngood = m
            # spread of matches across the frame: need edges for the distortion fit
            pairs.append((u1, u2)); rows.append(dict(session=sess, f1=r.f1, depth=r.depth, step=r.step,
                                                     course=r.track, dx=r.dx, dy=r.dy, n_inl=len(u1), n_good=ngood,
                                                     r_max=np.percentile(np.linalg.norm(u1, axis=1), 95)))
        print(sess, 'pairs matched', sum(1 for x in rows if x['session'] == sess), flush=True)
    R = pd.DataFrame(rows)
    # 1) focal length in air (px at 3840 wide) that makes the seafloor motion rigid
    fs = np.linspace(1200, 4000, 57); cs = [cost(f, pairs) for f in fs]
    best = minimize_scalar(lambda f: cost(f, pairs), bounds=(fs[max(np.argmin(cs) - 2, 0)], fs[min(np.argmin(cs) + 2, len(fs) - 1)]), method='bounded')
    f = best.x
    # bootstrap over pairs for f
    rng = np.random.default_rng(0); fb = []
    for _ in range(30):
        ii = rng.integers(0, len(pairs), len(pairs)); sub = [pairs[i] for i in ii]
        fb.append(minimize_scalar(lambda x: cost(x, sub), bounds=(f * 0.7, f * 1.3), method='bounded').x)
    # 2) camera height per pair at that f, and the paraxial (no-refraction) alternative
    for i, (u1, u2) in enumerate(pairs):
        s, ang, t, res, keep = robust_fit(to_ground(u1, f), to_ground(u2, f))
        R.loc[i, 'h'] = R.step[i] / np.linalg.norm(t)
        R.loc[i, 'rot_deg'] = np.degrees(ang); R.loc[i, 'scale'] = s
        # image direction of the camera motion = minus the scene motion; image x right, y down
        R.loc[i, 'img_dir_deg'] = np.degrees(np.arctan2(t[1], -t[0]))  # angle of (-t_x, t_y): (right, up) frame
        # central-only pixel scale (paraxial check): matches within 600 px of the centre
        c = np.linalg.norm(u1, axis=1) < 600
        if c.sum() > 10:
            R.loc[i, 'mpp_center'] = R.step[i] / np.linalg.norm(np.median(u2[c] - u1[c], axis=0))
    half = lambda px: np.tan(np.arcsin(np.sin(np.arctan(px / f)) / N_WATER))
    R['W'] = 2 * R.h * half(W_PX / 2); R['H'] = 2 * R.h * half(H_PX / 2)
    R['W_over_d'] = R.W / R.depth; R['H_over_d'] = R.H / R.depth
    R['Wc_over_d'] = W_PX * R.mpp_center / R.depth   # paraxial, centre-only scale (no distortion model)
    R.to_csv(prefix + '_pairs.csv', index=False)

    def linfit(y, x):
        A = np.c_[x, np.ones(len(x))]; k, b = np.linalg.lstsq(A, y, rcond=None)[0]
        r = y - A @ [k, b]; keep = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r))
        k, b = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        boot = []
        rng = np.random.default_rng(1); idx = np.nonzero(keep.values)[0]
        for _ in range(500):
            ii = rng.choice(idx, len(idx)); boot.append(np.linalg.lstsq(A[ii], y.values[ii], rcond=None)[0])
        boot = np.array(boot)
        return k, b, keep.sum(), (y - A @ [k, b])[keep].std(), np.percentile(boot, [5, 95], axis=0)

    kH, bH, nH, sH, ciH = linfit(R.H, R.depth); kW, bW, nW, sW, ciW = linfit(R.W, R.depth)
    hfov = 2 * np.degrees(np.arctan(1920 / f)); vfov = 2 * np.degrees(np.arctan(1080 / f))
    ang = np.deg2rad(R.img_dir_deg); cm = np.exp(1j * ang).mean()
    ratio = R.H / R.depth; boot_med = [np.median(np.random.default_rng(i).choice(ratio, len(ratio))) for i in range(500)]
    lines = [
        f'pairs used {len(R)} (' + ', '.join(f"{s} {n}" for s, n in R.session.value_counts().items()) + f'); depth d = -GPSAltitude {R.depth.min():.2f}-{R.depth.max():.2f} m',
        f'focal length in air f = {f:.0f} px at 3840 wide (bootstrap 5-95%: {np.percentile(fb,5):.0f}-{np.percentile(fb,95):.0f}) -> FOV in air {hfov:.1f} x {vfov:.1f} deg; '
        f'non-rigidity {best.fun:.4f} with refraction vs {cost(1e6, pairs):.4f} without',
        f'underwater FOV edge to edge {2*np.degrees(np.arctan(half(1920))):.1f} x {2*np.degrees(np.arctan(half(1080))):.1f} deg',
        f'H/d (short side, along track) median {ratio.median():.3f} (bootstrap 5-95% {np.percentile(boot_med,5):.3f}-{np.percentile(boot_med,95):.3f}), IQR {ratio.quantile(.25):.3f}-{ratio.quantile(.75):.3f}',
        f'W/d (long side, across track) median {R.W_over_d.median():.3f}, IQR {R.W_over_d.quantile(.25):.3f}-{R.W_over_d.quantile(.75):.3f}; centre-only paraxial W/d median {R.Wc_over_d.median():.3f}',
        f'fit H = {kH:.3f} d + {bH:.3f} m  (5-95%: k {ciH[0][0]:.3f}-{ciH[1][0]:.3f}, b {ciH[0][1]:.3f}-{ciH[1][1]:.3f}; {nH} pairs, resid sd {sH:.3f} m) -> offset b/k = {bH/kH:.3f} m',
        f'fit W = {kW:.3f} d + {bW:.3f} m  (5-95%: k {ciW[0][0]:.3f}-{ciW[1][0]:.3f}, b {ciW[0][1]:.3f}-{ciW[1][1]:.3f})',
        'per session H/d median: ' + ', '.join(f"{s} {(g.H/g.depth).median():.3f} (n {len(g)}, d med {g.depth.median():.2f})" for s, g in R.groupby('session')),
        f'camera motion direction in the image (0 = right, 90 = up): circular mean {np.degrees(np.angle(cm)):.1f} deg, '
        f'resultant length {abs(cm):.2f}, circular sd {np.degrees(np.sqrt(-2*np.log(abs(cm)))):.1f} deg',
        f'between-frame rotation median |{R.rot_deg.abs().median():.2f}| deg; scale median {R.scale.median():.4f}',
    ]
    open(prefix + '_summary.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
    np.save(prefix + '_fcurve.npy', np.c_[fs, cs])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
