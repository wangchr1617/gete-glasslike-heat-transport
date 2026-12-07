"""Transport and correlation estimators."""

import numpy as np

trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def hnemd(path, direction):
    data = np.loadtxt(path, ndmin=2)
    if data.shape != (10000, 5) or not np.isfinite(data).all():
        raise ValueError(f"Expected 10000 finite 5-column HNEMD samples: {path}")
    values = data[:, 4] if direction == "para" else data[:, 0] + data[:, 1]
    blocks = values.reshape(10, 1000).mean(axis=1)
    return float(values.mean()), float(blocks.std(ddof=1) / np.sqrt(10))


def tensor_row(t, parallel, perpendicular):
    p, sp = parallel
    x, sx = perpendicular
    if p <= 0 or x <= 0:
        raise ValueError("Positive directional conductivities required for ratio propagation")
    r = p / x
    return dict(
        temperature_K=t,
        kappa_parallel_W_mK=p,
        kappa_parallel_sem=sp,
        kappa_perpendicular_W_mK=x,
        kappa_perpendicular_sem=sx,
        kappa_trace_W_mK=(p + 2 * x) / 3,
        kappa_trace_sem=np.hypot(sp, 2 * sx) / 3,
        anisotropy_ratio=r,
        anisotropy_ratio_sem=r * np.hypot(sp / p, sx / x),
    )


def positive_integral(t, c, cap=None):
    t, c = np.asarray(t), np.asarray(c)
    if t.ndim != 1 or c.shape != t.shape or not np.isfinite(c).all() or not np.all(np.diff(t) > 0):
        raise ValueError("Finite correlations on a strictly increasing time grid required")
    crossing = np.flatnonzero(c[1:] <= 0)
    stop = int(crossing[0] + 1) if len(crossing) else len(c)
    if cap is not None:
        stop = min(stop, int(np.searchsorted(t, cap, side="right")))
    return float(trapezoid(c[:stop], t[:stop]))
