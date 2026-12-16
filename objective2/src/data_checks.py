
"""Numpy-only structural checks shared by the loader and the validator.

Every function returns a list of human-readable problems (empty list = OK) and is written
so that malformed input produces a message instead of an unexpected exception.
"""
import numpy as np

from config import N_FEATURES


def _keys(d):
    return set(d.files) if hasattr(d, "files") else set(d.keys())


def _read(d, key, name, problems):
    """Read one array; unreadable data (e.g. pickled objects) becomes a problem, not a crash."""
    try:
        return np.asarray(d[key])
    except Exception as e:  # noqa: BLE001
        problems.append(f"{name}: cannot read '{key}' ({type(e).__name__}: {e})")
        return None


def _check_metadata(d, keys, n_rows, name, problems):
    for k in ("recording", "start"):
        if k not in keys:
            continue
        a = _read(d, k, name, problems)
        if a is None:
            continue
        if a.ndim != 1:
            problems.append(f"{name}: '{k}' must be 1-D, got {a.ndim}-D (shape {a.shape})")
            continue
        if n_rows is not None and len(a) != n_rows:
            problems.append(f"{name}: '{k}' has {len(a)} entries but y has {n_rows}")
        if k == "recording":
            if a.dtype.kind not in "US":
                problems.append(f"{name}: 'recording' must hold text identifiers, got dtype {a.dtype}")
            elif len(a) and (np.char.str_len(np.char.strip(a.astype(str))) == 0).any():
                problems.append(f"{name}: 'recording' contains empty identifiers")
        else:
            if a.dtype.kind not in "iuf":
                problems.append(f"{name}: 'start' must be numeric, got dtype {a.dtype}")
            elif not np.isfinite(a).all():
                problems.append(f"{name}: 'start' contains NaN/inf")
            elif (a < 0).any():
                problems.append(f"{name}: 'start' contains negative values")


def check_split(d, name):
    """Problems for one train/test .npz (arrays X, y, recording, start)."""
    problems, keys = [], _keys(d)
    for k in ("X", "y", "recording", "start"):
        if k not in keys:
            extra = " (train/test recording overlap cannot be verified)" if k == "recording" else ""
            problems.append(f"{name}: missing array '{k}'{extra}")

    X = _read(d, "X", name, problems) if "X" in keys else None
    y = _read(d, "y", name, problems) if "y" in keys else None

    if X is not None:
        if X.ndim != 2:
            problems.append(f"{name}: X must be 2-D, got {X.ndim}-D")
        elif X.shape[1] != N_FEATURES:
            problems.append(f"{name}: X has {X.shape[1]} features, expected {N_FEATURES}")
        if X.dtype.kind != "f":
            problems.append(f"{name}: X dtype must be floating point, got {X.dtype}")
        elif not np.isfinite(X).all():
            problems.append(f"{name}: features contain NaN/inf")
    if y is not None:
        if y.ndim != 1:
            problems.append(f"{name}: y must be 1-D, got {y.ndim}-D")
        if y.dtype.kind not in "biuf":
            problems.append(f"{name}: y dtype must be numeric, got {y.dtype}")
        elif not np.isin(y, [0, 1]).all():
            problems.append(f"{name}: labels must be 0/1, found {np.unique(y)[:5]}")
    if X is not None and y is not None and X.ndim == 2 and y.ndim == 1:
        if len(X) != len(y):
            problems.append(f"{name}: X has {len(X)} rows but y has {len(y)}")
        if len(y) == 0:
            problems.append(f"{name}: empty split")

    n_rows = len(y) if (y is not None and y.ndim == 1) else None
    _check_metadata(d, keys, n_rows, name, problems)
    return problems


def check_scaler(sc, name="scaler"):
    """Problems for scaler.npz: float mean/std, shape (115,), finite, std strictly positive."""
    problems, keys, ok = [], _keys(sc), {}
    for k in ("mean", "std"):
        if k not in keys:
            problems.append(f"{name}: missing '{k}'")
            continue
        a = _read(sc, k, name, problems)
        if a is None:
            continue
        if a.dtype.kind != "f":
            problems.append(f"{name}: '{k}' must be floating point, got dtype {a.dtype}")
        elif a.shape != (N_FEATURES,):
            problems.append(f"{name}: '{k}' shape {a.shape}, expected ({N_FEATURES},)")
        elif not np.isfinite(a).all():
            problems.append(f"{name}: '{k}' contains NaN/inf")
        else:
            ok[k] = a
    if "std" in ok and (ok["std"] <= 0).any():
        problems.append(f"{name}: 'std' must be strictly positive")
    return problems
