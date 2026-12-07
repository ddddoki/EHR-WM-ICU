"""Use a robust pre-origin MAP reference when near-continuous monitoring is available."""
import numpy as np


def reference(history):
    rows = np.asarray(history)[:, -6:, :]
    if rows.shape[1:] != (6, 34):
        raise ValueError("Expected at least six 34-feature half-hour history rows.")
    level = rows[:, :, 1] * 15.0 + 75.0
    recent = (rows[:, :, 17] > 0) & (rows[:, :, 18] * 1440 <= 10.00001)
    dense = rows[:, :, 19] >= np.log(4.0) - 1e-6
    usable = recent & dense & np.isfinite(level)
    eligible = usable[:, -1] & (usable.sum(axis=1) >= 5)
    value = np.full(len(rows), np.nan)
    value[eligible] = np.nanmedian(np.where(usable[eligible], level[eligible], np.nan), axis=1)
    return value


def blend(forecast, anchor, weight=0.5):
    forecast = np.asarray(forecast, dtype=float)
    if forecast.shape != (len(anchor), 5):
        raise ValueError("Expected five MAP point forecasts per origin.")
    output = forecast.copy()
    ok = np.isfinite(anchor)
    output[ok] += weight * (anchor[ok, None] - output[ok])
    return output


def persistent_reference(history):
    recent = reference(history)
    earlier = reference(history[:, :-6])
    return np.where(abs(recent-earlier)<=5.0, recent, np.nan)
