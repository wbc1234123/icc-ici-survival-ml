"""外层 OOF 性能评估：折内 IPCW AUC、Harrell/Uno C、Brier、患者层配对 bootstrap、
ROC 曲线（折内加权混合）、三分位校准、决策曲线。只读预测，不拟合模型。"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_curve
from sksurv.nonparametric import CensoringDistributionEstimator
import icc_config as C


def bootstrap_weights(n, b=1000, seed=C.SEED):
    """患者层 bootstrap 抽样次数矩阵（b×n），所有模型共用以便配对比较。"""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=b).astype(float)


class FoldEvaluator:
    """在 5 次重复 × 5 折结构上评估 (5,n,3) 概率；任何比较都只在同一折内进行。"""

    def __init__(self, y, folds, wc, wt, mult):
        self.y, self.folds, self.wc, self.wt, self.mult = y, folds, wc, wt, mult
        self.auc_pairs, self.c_pairs = {}, {}
        self.uno = np.zeros_like(folds, dtype=float)
        T, E = y['time'], y['event']
        for r in range(len(folds)):
            ai, aj = [], []
            for f in np.unique(folds[r]):
                ix = np.flatnonzero(folds[r] == f)
                it, jt = np.meshgrid(ix, ix, indexing='ij')
                comp = E[it] & ((T[it] < T[jt]) | ((T[it] == T[jt]) & ~E[jt]))
                ai.extend(it[comp]); aj.extend(jt[comp])
                g = CensoringDistributionEstimator().fit(y[folds[r] != f])
                use = ix[T[ix] < C.HORIZONS[-1]]
                self.uno[r, use] = g.predict_ipcw(y[use]) ** 2
            ai, aj = np.asarray(ai, int), np.asarray(aj, int)
            self.c_pairs[r] = (ai, aj, mult[:, ai] * mult[:, aj])
            for h in range(len(C.HORIZONS)):
                ai, aj = [], []
                for f in np.unique(folds[r]):
                    cs = np.flatnonzero((folds[r] == f) & (wc[r, :, h] > 0))
                    ts = np.flatnonzero((folds[r] == f) & (wt[r, :, h] > 0))
                    i, j = np.meshgrid(cs, ts, indexing='ij'); ai.extend(i.ravel()); aj.extend(j.ravel())
                ai, aj = np.asarray(ai, int), np.asarray(aj, int)
                self.auc_pairs[r, h] = (ai, aj, wc[r, ai, h] * wt[r, aj, h], mult[:, ai] * mult[:, aj])

    def __call__(self, p):
        assert p.shape == self.wc.shape and np.isfinite(p).all()
        nr, _, nh = p.shape; B = len(self.mult)
        a, ba = np.empty((nr, nh)), np.empty((nr, nh, B))
        c, u, bc, bu = [], [], [], []
        for r in range(nr):
            for h in range(nh):
                i, j, w, mm = self.auc_pairs[r, h]
                d = p[r, i, h] - p[r, j, h]; s = (d > 0).astype(float) + .5 * (d == 0)
                a[r, h] = np.dot(w, s) / w.sum(); den = mm @ w
                ba[r, h] = np.divide(mm @ (w * s), den, out=np.full(B, np.nan), where=den > 0)
            i, j, mm = self.c_pairs[r]
            d = p[r, i, -1] - p[r, j, -1]; s = (d > 1e-8).astype(float) + .5 * (np.abs(d) <= 1e-8)
            den = mm.sum(axis=1); c.append(s.mean())
            bc.append(np.divide(mm @ s, den, out=np.full(B, np.nan), where=den > 0))
            w = self.uno[r, i]; den = mm @ w; u.append(np.dot(w, s) / w.sum())
            bu.append(np.divide(mm @ (w * s), den, out=np.full(B, np.nan), where=den > 0))
        loss = self.wc * (1 - p) ** 2 + self.wt * p ** 2
        brier = loss.mean(axis=(0, 1))
        bb = (self.mult @ loss.mean(axis=0)) / self.mult.sum(axis=1)[:, None]
        boot_auc = ba.mean(axis=0).T
        return dict(auc=a.mean(axis=0), mean_auc=a.mean(), repeat_auc=a, cindex=np.mean(c), uno_c=np.mean(u),
                    brier=brier, mean_brier=brier.mean(), boot_auc=boot_auc, boot_mean_auc=boot_auc.mean(axis=1),
                    boot_cindex=np.mean(bc, axis=0), boot_uno_c=np.mean(bu, axis=0),
                    boot_brier=bb, boot_mean_brier=bb.mean(axis=1))


def ci(v):
    """百分位 95% 区间；有效重抽样不足 95% 时返回 NaN。"""
    g = np.asarray(v)[np.isfinite(v)]
    if len(g) < .95 * len(v):
        return np.nan, np.nan, len(g)
    lo, hi = np.quantile(g, [.025, .975])
    return float(lo), float(hi), len(g)


def calibration_line(p, wc, wt):
    """IPCW 加权 logistic 校准截距与斜率。"""
    z = logit(np.clip(p, 1e-6, 1 - 1e-6))
    if np.std(z) < 1e-10:
        return np.array([np.nan, np.nan])

    def loss(v):
        q = v[0] + v[1] * z; d = (wc + wt) * expit(q) - wc
        return np.mean((wc + wt) * np.logaddexp(0, q) - wc * q), np.array([d.mean(), (d * z).mean()])
    r = minimize(loss, [0., 1.], jac=True, method='L-BFGS-B', bounds=[(-30, 30), (-20, 20)])
    return r.x if r.success else np.array([np.nan, np.nan])


def roc_mixture(p, wc, wt, folds):
    """各重复、各折加权 ROC 折线按 AUC 分母权重混合；曲线下面积恰为折内 AUC。"""
    curves, nr = [], len(p)
    for r in range(nr):
        fs = np.unique(folds[r])
        ds = [float(wc[r, folds[r] == f].sum() * wt[r, folds[r] == f].sum()) for f in fs]
        for f, d in zip(fs, ds):
            if d <= 0:
                continue
            ix = (folds[r] == f) & ((wc[r] + wt[r]) > 0)
            xx, yy, _ = roc_curve(wc[r, ix] > 0, p[r, ix], sample_weight=wc[r, ix] + wt[r, ix], drop_intermediate=False)
            ux = np.unique(xx)
            curves.append((ux, np.array([yy[xx == v].min() for v in ux]),
                           np.array([yy[xx == v].max() for v in ux]), d / sum(ds) / nr))
    grid = np.unique(np.concatenate([v[0] for v in curves]))
    lower, upper = np.zeros(len(grid)), np.zeros(len(grid))
    for xx, lo, hi, w in curves:
        for k, x in enumerate(grid):
            q = np.searchsorted(xx, x)
            if q < len(xx) and xx[q] == x:
                l, u = lo[q], hi[q]
            else:
                t = (x - xx[q - 1]) / (xx[q] - xx[q - 1]); l = u = hi[q - 1] * (1 - t) + lo[q] * t
            lower[k] += w * l; upper[k] += w * u
    return np.repeat(grid, 2), np.column_stack([lower, upper]).ravel()


def calibration_tertiles(p, wc, wt, groups=3):
    rows = []
    for r in range(len(p)):
        bins = np.searchsorted(np.quantile(p[r], np.linspace(0, 1, groups + 1)[1:-1]), p[r], side='right')
        for g in range(groups):
            ix = bins == g; den = (wc[r, ix] + wt[r, ix]).sum()
            rows.append(dict(repeat=r, group=g + 1, n=int(ix.sum()),
                             predicted=float(np.mean(p[r, ix])) if ix.any() else np.nan,
                             observed=float(wc[r, ix].sum() / den) if den else np.nan))
    return rows


def net_benefit(p, wc, wt, thresholds=np.linspace(.05, .8, 151)):
    rows = []
    for t in thresholds:
        pos = p >= t; odds = t / (1 - t)
        rows.append(dict(threshold=float(t), net_benefit=float(np.mean(wc * pos - wt * pos * odds)),
                         treat_all=float(np.mean(wc - wt * odds)), treat_none=0.))
    return rows
