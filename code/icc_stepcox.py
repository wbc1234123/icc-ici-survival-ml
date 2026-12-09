"""传统对照：源字段单变量 Cox 似然比筛选（P<0.05）+ 向后逐步剔除（P>0.05），Efron 结。"""
from dataclasses import dataclass, field
import warnings
import numpy as np
from scipy.stats import chi2
from sklearn.exceptions import ConvergenceWarning
from sksurv.linear_model import CoxPHSurvivalAnalysis


def _validate(X, y):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError('invalid Cox input matrix')
    if not np.isfinite(y['time']).all() or np.any(y['time'] <= 0) or not y['event'].any():
        raise ValueError('invalid Cox outcome or no events')
    return X


def efron_terms(X, y, beta):
    """Efron 部分对数似然、得分向量与观测信息矩阵（未惩罚）。"""
    X = np.asarray(X, float)
    eta = X @ np.asarray(beta, float)
    eta = eta - (float(np.max(eta)) if len(eta) else 0.)
    rr = np.exp(eta)
    p = X.shape[1]
    ll, grad, info = 0., np.zeros(p), np.zeros((p, p))
    for t in np.unique(y['time'][y['event']]):
        dm = y['event'] & (y['time'] == t); rm = y['time'] >= t; d = int(dm.sum())
        xd, xr, wd, wr = X[dm], X[rm], rr[dm], rr[rm]
        s0, e0 = wr.sum(), wd.sum()
        s1, e1 = xr.T @ wr, xd.T @ wd
        s2, e2 = (xr.T * wr) @ xr, (xd.T * wd) @ xd
        ll += eta[dm].sum(); grad += xd.sum(axis=0)
        for j in range(d):
            f = j / d; den = s0 - f * e0
            if not np.isfinite(den) or den <= 0:
                raise FloatingPointError('nonpositive Efron risk denominator')
            m = (s1 - f * e1) / den
            ll -= np.log(den); grad -= m; info += (s2 - f * e2) / den - np.outer(m, m)
    return float(ll), grad, info


def cox_fit(X, y):
    """无惩罚 Cox；带分离/收敛/信息矩阵数值门槛，失败即抛错。"""
    X = _validate(X, y)
    if X.shape[1] == 0:
        return None, efron_terms(X, y, np.zeros(0))[0], {}
    if np.linalg.matrix_rank(X - X.mean(0)) < X.shape[1]:
        raise ValueError('rank-deficient Cox design')
    with warnings.catch_warnings():
        warnings.filterwarnings('error', category=ConvergenceWarning)
        warnings.filterwarnings('error', category=RuntimeWarning)
        m = CoxPHSurvivalAnalysis(alpha=0., ties='efron', n_iter=1000, tol=1e-9).fit(X, y)
    ll, sc, info = efron_terms(X, y, m.coef_)
    eig = np.linalg.eigvalsh(info)
    diag = dict(loglik=ll, max_abs_score=float(np.max(np.abs(sc))),
                max_abs_coefficient=float(np.max(np.abs(m.coef_))),
                min_information_eigenvalue=float(eig.min()), information_condition=float(np.linalg.cond(info)))
    if not np.isfinite(m.coef_).all() or not np.isfinite(ll):
        raise ValueError('nonfinite Cox solution')
    if diag['max_abs_coefficient'] > 25.:
        raise ValueError('Cox coefficient magnitude >25: possible separation')
    if diag['max_abs_score'] > 1e-3 or eig.min() <= 1e-8 or diag['information_condition'] > 1e12:
        raise ValueError('Cox score/information numerical convergence gate failed')
    return m, ll, diag


def univariable_lr(X, y, groups):
    X = _validate(X, y)
    ll0 = cox_fit(X[:, :0], y)[1]
    rows = []
    for order, (name, idx) in enumerate(groups.items()):
        idx = np.asarray(idx, int)
        row = dict(field=name, order=order, df=len(idx), p=np.nan, lr=np.nan, status='failed')
        try:
            if len(idx) == 0:
                raise ValueError('no nonconstant encoded columns')
            _, ll, diag = cox_fit(X[:, idx], y)
            if ll < ll0 - 1e-6:
                raise ValueError('Cox likelihood below nested null')
            lr = max(0., 2 * (ll - ll0))
            row.update(lr=lr, p=float(chi2.sf(lr, len(idx))), status='ok', **diag)
        except Exception as exc:
            row['error'] = type(exc).__name__ + ': ' + str(exc)
        rows.append(row)
    return rows


@dataclass
class StepCox:
    model: object
    selected_fields: list
    indices: np.ndarray
    logs: list = field(default_factory=list)
    available_fields: list = field(default_factory=list)
    km_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    km_survival: np.ndarray = field(default_factory=lambda: np.ones(0))
    diagnostics: dict = field(default_factory=dict)

    def predict_proba(self, X, times):
        X, times = np.asarray(X, float), np.asarray(times, float)
        if self.model is None:          # 无入选字段：训练集 KM
            j = np.searchsorted(self.km_times, times, side='right')
            return np.tile(1 - np.r_[1., self.km_survival][j], (len(X), 1))
        fs = self.model.predict_survival_function(X[:, self.indices])
        out = 1 - np.asarray([np.r_[1., f.y][np.searchsorted(f.x, times, side='right')] for f in fs])
        if not np.isfinite(out).all() or np.any(out < -1e-10) or np.any(out > 1 + 1e-10):
            raise FloatingPointError('invalid StepCox probabilities')
        return np.clip(out, 0., 1.)


def _km(y):
    ts = np.unique(y['time'][y['event']]); s, prod = [], 1.
    for t in ts:
        prod *= 1 - np.sum(y['event'] & (y['time'] == t)) / np.sum(y['time'] >= t); s.append(prod)
    return ts, np.asarray(s)


def fit_stepcox(X, y, groups, p_in=.05, p_out=.05):
    X = _validate(X, y)
    groups = {k: np.asarray(v, int) for k, v in groups.items()}
    rows = univariable_lr(X, y, groups)
    logs = [dict(stage='univariable', **r) for r in rows]
    avail = [r['field'] for r in rows if r['status'] == 'ok']
    keep = [r['field'] for r in sorted(rows, key=lambda z: (z['p'] if np.isfinite(z['p']) else np.inf, z['order']))
            if r['status'] == 'ok' and r['p'] < p_in]
    cols = lambda fs: np.concatenate([groups[f] for f in fs]) if fs else np.zeros(0, int)
    it = 0
    while keep:
        idx = cols(keep)
        model, ll, diag = cox_fit(X[:, idx], y)
        cand = []
        for f in keep:
            lr = 2 * (ll - cox_fit(X[:, cols([g for g in keep if g != f])], y)[1])
            if lr < -1e-6:
                raise ValueError('full Cox likelihood below reduced fit')
            p = float(chi2.sf(max(lr, 0.), len(groups[f])))
            cand.append((f, p))
            logs.append(dict(stage='backward', iteration=it, field=f, lr=max(lr, 0.), df=len(groups[f]), p=p, status='ok'))
        worst, wp = max(cand, key=lambda z: (z[1], -list(groups).index(z[0])))
        if wp <= p_out:
            return StepCox(model, keep.copy(), idx, logs, avail, diagnostics=diag)
        logs.append(dict(stage='removed', iteration=it, field=worst, p=wp))
        keep.remove(worst); it += 1
    ts, ss = _km(y)
    logs.append(dict(stage='empty_selection', status='training_KM'))
    return StepCox(None, [], np.zeros(0, int), logs, avail, ts, ss, diagnostics={'empty_selection': True})
