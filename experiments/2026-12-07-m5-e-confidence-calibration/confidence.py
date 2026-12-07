"""Frozen, scalar confidence calibration for the three-seed M5-E ensemble."""
import numpy as np
from scipy.special import expit, logit

HIGH = 0.80
TARGET = 0.05


def calibrated_probability(mean_seed_probability, temperature):
    p = np.asarray(mean_seed_probability, dtype=np.float64)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and in [0,1].")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive.")
    return expit(logit(p) / temperature)


def select_temperature(p, ordinary, patient):
    confidence = np.maximum(p, 1 - p)
    levels = np.unique(np.r_[0.5, confidence[(confidence > 0.5) & (confidence < HIGH)], HIGH])
    cuts = np.r_[(levels[1:] + levels[:-1]) / 2, HIGH]
    # Each template contributes equal total mass within each family.
    def exceed(mask):
        _, inverse, counts = np.unique(patient[mask], return_inverse=True, return_counts=True)
        order = np.argsort(confidence[mask])
        weight = 1. / counts[inverse[order]] / len(counts)
        tail = np.r_[np.cumsum(weight[::-1])[::-1], 0.]
        return tail[np.searchsorted(confidence[mask][order], cuts, side="left")]
    normal = exceed(ordinary)
    equiv = exceed(~ordinary)
    slack = np.minimum(normal - TARGET, TARGET - equiv)
    tied = np.flatnonzero(np.isclose(slack, slack.max(), rtol=0., atol=1e-12))
    best = tied[-1]
    cut = float(cuts[best])
    return dict(raw_confidence_cut=cut, temperature=float(logit(cut) / logit(HIGH)),
                calibration_ordinary=float(normal[best]), calibration_equivalent=float(equiv[best]),
                min_margin=float(slack[best]))
