"""Drift метрикалары: PSI және KS тесті."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(reference, current, bins=10):
    """Population Stability Index. < 0.1: тұрақты, 0.1–0.2: орташа өзгеріс, > 0.2: drift."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features, psi_threshold=0.2, ks_alpha=0.01):
    rows = []
    for f in features:
        ks = ks_2samp(reference[f], current[f])
        p = psi(reference[f].values, current[f].values)
        rows.append(dict(feature=f, PSI=p, KS_stat=ks.statistic, KS_p=ks.pvalue,
                         drift=(p > psi_threshold) or (ks.pvalue < ks_alpha and ks.statistic > 0.1)))
    return pd.DataFrame(rows).set_index("feature")
