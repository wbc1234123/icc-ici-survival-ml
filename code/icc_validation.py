"""嵌套交叉验证的折划分、IPCW 权重、时点 AUC/Brier、配置选择规则与折内字段筛选器。"""
import warnings
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.exceptions import ConvergenceWarning
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator
from sksurv.metrics import concordance_index_censored
import icc_config as C
from icc_models import FoldEncoder, coxnet_at


# ---------------------------------------------------------------- 折
def strata(y):
    """分层：24 个月内事件 / 24 个月内删失 / 随访超过 24 个月。"""
    return np.where(y['time'] > 730., 2, np.where(y['event'], 0, 1))


def outer_folds(x, y):
    out = []
    for rep in range(5):
        skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED + rep)
        for fold, (tr, te) in enumerate(skf.split(x, strata(y))):
            out.append((rep, fold, tr, te))
    return out


def task_seed(outcome, rep, fold, final=False):
    return C.SEED + (4000 if outcome == 'OS' else 3000) + (9999 if final else rep * 100 + fold)


def inner_folds(ytrain, seed):
    return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.arange(len(ytrain)), strata(ytrain)))


# ---------------------------------------------------------------- 指标
def ipcw(ytr, yte, times=C.HORIZONS):
    """病例（t_i≤τ 且事件）权重 1/G(t_i)，对照（t_i>τ）权重 1/G(τ)；G 来自训练集删失分布。"""
    ce = CensoringDistributionEstimator().fit(ytr)
    wc = np.zeros((len(yte), len(times))); wt = np.zeros_like(wc)
    for j, t in enumerate(times):
        case = yte['event'] & (yte['time'] <= t); ctrl = yte['time'] > t
        gt = float(ce.predict_proba([t])[0]); gi = ce.predict_proba(yte['time'][case])
        assert gt > 0 and (gi > 0).all() and np.isfinite(gi).all()
        wc[case, j] = 1 / gi; wt[ctrl, j] = 1 / gt
    return wc, wt


def auc_terms(risk, wc, wt, tol=0.):
    assert np.isfinite(risk).all() and np.isfinite(wc).all() and np.isfinite(wt).all()
    den = float(wc.sum() * wt.sum())
    if den == 0:
        return 0., 0.
    case, ctrl = wc > 0, wt > 0
    d = risk[case, None] - risk[None, ctrl]
    credit = (d > tol).astype(float) + .5 * (np.abs(d) <= tol)
    return float(np.sum(credit * wc[case, None] * wt[None, ctrl])), den


def auc_brier(p, wc, wt, fold):
    """三个时点 IPCW AUC 的平均（各折分子/分母相加，只做折内比较）与 IPCW Brier。"""
    if not np.isfinite(p).all():
        return np.nan, np.nan
    aucs = []
    for h in range(p.shape[1]):
        parts = [auc_terms(p[fold == k, h], wc[fold == k, h], wt[fold == k, h]) for k in np.unique(fold)]
        num = sum(a for a, _ in parts); den = sum(b for _, b in parts)
        if den <= 0:
            return np.nan, np.nan
        aucs.append(num / den)
    return float(np.mean(aucs)), float(np.mean(wc * (1 - p) ** 2 + wt * p ** 2))


def pick(scores, keys, nfields, tol=1e-12):
    """AUC 距最高 ≤0.005 的候选中取 Brier 最低，再取字段最少，再按注册顺序。"""
    ok = [k for k in keys if np.isfinite(scores[k][0]) and np.isfinite(scores[k][1])]
    if not ok:
        raise ValueError('No complete valid candidate')
    top = max(scores[k][0] for k in ok)
    near = [k for k in ok if scores[k][0] >= top - .005 - tol]
    b = min(scores[k][1] for k in near); near = [k for k in near if scores[k][1] <= b + tol]
    m = min(nfields.get(k, np.inf) for k in near); near = [k for k in near if nfields.get(k, np.inf) <= m + tol]
    return next(k for k in keys if k in near)


def km_event_prob(y, times=C.HORIZONS):
    t, s = kaplan_meier_estimator(y['event'], y['time'])
    i = np.searchsorted(t, times, side='right') - 1
    return 1 - np.where(i >= 0, s[np.maximum(i, 0)], 1.)


def train_concordance(y, risk):
    v = concordance_index_censored(y['event'], y['time'], risk, tied_tol=1e-8)
    return dict(train_cindex=float(v[0]), train_concordant=int(v[1]), train_discordant=int(v[2]),
                train_tied_risk=int(v[3]), train_tied_time=int(v[4]))


# ---------------------------------------------------------------- 折内字段筛选
class FoldInputs:
    """一个训练/验证对：编码矩阵 + LASSO/ENet 掩码 + 两条 RFE 淘汰路径（全部只用训练部分）。"""

    def __init__(self, train, valid, y, seed):
        self.enc = FoldEncoder().fit(train)
        self.a, self.b = self.enc.transform(train), self.enc.transform(valid)
        self.rawa, self.rawb = self.enc.transform(train, False), self.enc.transform(valid, False)
        self.y, self.seed = y, seed
        self.fields = list(dict.fromkeys(self.enc.sources))
        self.paths, self.trace, self.errors, self._masks = {}, [], [], {}
        self._rfe()

    def _rfe(self):
        src = self.enc.sources
        for sel in ['RFE_Cox', 'RFE_RSF']:
            remain, path = self.fields.copy(), {}
            rng = np.random.default_rng(self.seed + 37)
            itr, iva = next(StratifiedShuffleSplit(1, test_size=.25, random_state=self.seed + 19)
                            .split(self.a, self.y['event']))
            try:
                while len(remain) >= 2:
                    path[len(remain)] = remain.copy()
                    if len(remain) == 2:
                        break
                    cols = np.isin(src, remain); s = src[cols]; score0 = None
                    if sel == 'RFE_Cox':       # 组 RMS 系数（ridge Cox α=10，失败退到 100）
                        m = None
                        for alpha in [10., 100.]:
                            try:
                                with warnings.catch_warnings():
                                    warnings.simplefilter('error', ConvergenceWarning)
                                    m = CoxPHSurvivalAnalysis(alpha=alpha, ties='efron', n_iter=500).fit(self.a[:, cols], self.y)
                                break
                            except Exception as e:
                                self.errors.append(dict(stage='RFE_Cox_rank', n_fields=len(remain), alpha=alpha, error=str(e)[:180]))
                        if m is None:
                            raise ValueError('ridge-Cox RFE ranking failed')
                        imp = {f: float(np.sqrt(np.mean(m.coef_[s == f] ** 2))) for f in remain}
                    else:                      # 训练内 75/25 拆分上的 RSF 置换重要性（每字段 2 次）
                        aa = self.rawa[:, cols]
                        m = RandomSurvivalForest(n_estimators=64, min_samples_leaf=5, max_depth=4, max_features='sqrt',
                                                 random_state=self.seed + len(remain), n_jobs=1).fit(aa[itr], self.y[itr])
                        xv, yv = aa[iva].copy(), self.y[iva]
                        score0 = float(concordance_index_censored(yv['event'], yv['time'], m.predict(xv))[0])
                        perm = []
                        for f in remain:
                            cf = np.flatnonzero(s == f)
                            for _ in range(2):
                                z = xv.copy(); z[:, cf] = xv[rng.permutation(len(xv))][:, cf]; perm.append(z)
                        pp = m.predict(np.vstack(perm)).reshape(len(remain), 2, len(xv))
                        imp = {f: float(np.mean([score0 - concordance_index_censored(yv['event'], yv['time'], pp[j, k])[0]
                                                 for k in range(2)])) for j, f in enumerate(remain)}
                    drop = min(remain, key=lambda f: (imp[f], self.fields.index(f)))
                    self.trace.append(dict(selector=sel, n_fields=len(remain), removed=drop, importance=imp[drop],
                                           ranking_subset_cindex=score0))
                    remain.remove(drop)
                self.paths[sel] = path
            except Exception as e:
                self.paths[sel] = {}
                self.errors.append(dict(stage='RFE_path', selector=sel, error=type(e).__name__ + ': ' + str(e)[:200]))

    def mask(self, op):
        key = (op['selector'], op['subset'])
        if key not in self._masks:
            try:
                sel, v = key
                if sel == 'All' or op['algorithm'] == 'stepcox':
                    keep = self.fields
                elif sel.startswith('RFE_'):
                    keep = self.paths[sel][min(int(v), len(self.fields))]
                else:
                    m = coxnet_at(self.a, self.y, 1. if sel == 'LASSO' else .5, float(v))
                    keep = set(self.enc.sources[np.abs(m.coef_[:, 0]) > 1e-8])
                mk = np.isin(self.enc.sources, list(keep))
                if not mk.any():
                    raise ValueError('empty selected set')
                self._masks[key] = mk
            except Exception as e:
                self._masks[key] = e
        r = self._masks[key]
        if isinstance(r, Exception):
            raise r
        return r

    def matrices(self, op):
        mk = self.mask(op); tree = op['algorithm'] in C.TREE_LEARNERS
        return mk, (self.rawa if tree else self.a)[:, mk], (self.rawb if tree else self.b)[:, mk]
