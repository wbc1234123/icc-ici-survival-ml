"""折内预处理、10 种生存学习器、概率输出与 logit 再校准。"""
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest, ExtraSurvivalTrees, GradientBoostingSurvivalAnalysis
from sksurv.svm import FastKernelSurvivalSVM
import xgboost as xgb
import icc_config as C


# ---------------------------------------------------------------- 预处理
class FoldEncoder:
    """仅用训练折：缺失>30%/常数/完全重复列剔除；中位数填补；
    频数<5 的类别并为“其他低频”；以最常见类别为参照做哑变量；标准化。"""

    def fit(self, x):
        self.cols, self.rules, self.dropped = [], {}, []
        blocks, src = [], []
        for f in x.columns:
            s = x[f]
            if s.isna().mean() > .3:
                self.dropped.append((f, 'missing>30%')); continue
            if s.nunique(dropna=True) <= 1:
                self.dropped.append((f, 'constant')); continue
            dup = next((o for o in self.cols if s.equals(x[o])), None)
            if dup is not None:
                self.dropped.append((f, 'duplicate:' + dup)); continue
            if f in C.CONTINUOUS:
                v = pd.to_numeric(s, errors='raise'); med = float(v.median())
                block = v.fillna(med).to_numpy(float)[:, None]; rule = ('num', med)
            else:
                v = s.fillna('未知').astype(str); n = v.value_counts()
                common = sorted(n[n >= 5].index)
                v = v.where(v.isin(common), '其他低频')
                levels = sorted(set(v) | {'其他低频', '未知'})
                ref = sorted(v.value_counts().index, key=lambda z: (-int((v == z).sum()), z))[0]
                levels = [z for z in levels if z != ref]
                block = np.column_stack([(v == z).astype(float) for z in levels]); rule = ('cat', common, levels, ref)
            self.cols.append(f); self.rules[f] = rule; blocks.append(block); src += [f] * block.shape[1]
        a = np.column_stack(blocks)
        self.keep = np.std(a, axis=0) > 1e-10
        self.sources = np.asarray(src)[self.keep]
        a = a[:, self.keep]
        assert a.shape[1] > 0 and np.isfinite(a).all()
        self.scaler = StandardScaler().fit(a)
        self.groups = {f: np.flatnonzero(self.sources == f) for f in dict.fromkeys(self.sources)}
        return self

    def transform(self, x, scaled=True):
        blocks = []
        for f in self.cols:
            rule, s = self.rules[f], x[f]
            if rule[0] == 'num':
                blocks.append(pd.to_numeric(s, errors='raise').fillna(rule[1]).to_numpy(float)[:, None])
            else:
                v = s.fillna('未知').astype(str); v = v.where(v.isin(rule[1]), '其他低频')
                blocks.append(np.column_stack([(v == z).astype(float) for z in rule[2]]))
        z = np.column_stack(blocks)[:, self.keep]
        assert np.isfinite(z).all()
        return self.scaler.transform(z) if scaled else z


# ---------------------------------------------------------------- 超参数网格
def grid(alg):
    b = {'algorithm': alg}
    if alg == 'cox':
        return [b]
    if alg == 'ridge':
        return [dict(b, alpha=v) for v in [.1, 10., 1000.]]
    if alg in ('lasso', 'enet'):
        return [dict(b, mix=1. if alg == 'lasso' else .5, frac=v) for v in [.01, .1, .5]]
    if alg in ('rsf', 'extra'):
        return [dict(b, trees=160, leaf=5, depth=None, features='sqrt'),
                dict(b, trees=160, leaf=10, depth=4, features=.5)]
    if alg == 'gbs':
        return [dict(b, trees=100, eta=.03, depth=1), dict(b, trees=150, eta=.03, depth=2)]
    if alg == 'xgb_cox':
        return [dict(b, trees=200, eta=.02, depth=d, reg=r) for d, r in [(1, 1.), (2, 10.), (2, 100.)]]
    if alg == 'xgb_aft':
        return [dict(b, trees=200, eta=.02, depth=d, reg=10., dist=dt, scale=s)
                for d, dt, s in [(1, 'normal', .75), (2, 'normal', 1.5), (1, 'logistic', .75), (2, 'logistic', 1.5)]]
    if alg == 'svm':
        return [dict(b, alpha=a, kernel=k, gamma=1.) for a, k in [(.1, 'linear'), (1., 'linear'), (1., 'rbf')]]
    raise ValueError(alg)


def registry():
    """47 个机器学习工作流（筛选器 × 学习器）共 2409 个配置 + 传统 UniCox/逐步 Cox。"""
    reg = {}
    for sel in C.SELECTORS:
        subsets = [None] if sel == 'All' else [.01, .03, .1, .3] if sel in ('LASSO', 'ENet') else list(range(2, 44))
        for alg in C.LEARNERS:
            if alg == 'cox' and sel in ('All', 'LASSO', 'ENet'):
                continue
            reg[f'{sel} -> {alg}'] = [dict(op, selector=sel, subset=s) for s in subsets for op in grid(alg)]
    assert len(reg) == 47 and sum(map(len, reg.values())) == 2409
    reg[C.STEPCOX] = [dict(algorithm='stepcox', selector=C.STEPCOX, subset=None)]
    return reg


REGISTRY = registry()


# ---------------------------------------------------------------- 学习器
def coxnet_at(a, y, mix, frac, baseline=False):
    """以路径最大 alpha 的 frac 倍拟合弹性网 Cox。"""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='all coefficients are zero.*')
        top = CoxnetSurvivalAnalysis(n_alphas=3, alpha_min_ratio=.5, l1_ratio=mix, max_iter=100000).fit(a, y)
        return CoxnetSurvivalAnalysis(alphas=[float(top.alphas_[0]) * frac], l1_ratio=mix, max_iter=100000,
                                      fit_baseline_model=baseline).fit(a, y)


def fit_learner(alg, op, a, y, seed):
    with warnings.catch_warnings():
        warnings.filterwarnings('error', category=ConvergenceWarning)
        warnings.filterwarnings('error', category=RuntimeWarning)
        if alg in ('cox', 'ridge'):
            m = CoxPHSurvivalAnalysis(alpha=0. if alg == 'cox' else op['alpha'], ties='efron', n_iter=1000).fit(a, y)
        elif alg in ('lasso', 'enet'):
            m = coxnet_at(a, y, op['mix'], op['frac'], True)
        elif alg in ('rsf', 'extra'):
            cls = RandomSurvivalForest if alg == 'rsf' else ExtraSurvivalTrees
            m = cls(n_estimators=op['trees'], min_samples_leaf=op['leaf'], max_depth=op['depth'],
                    max_features=op['features'], random_state=seed, n_jobs=1).fit(a, y)
        elif alg == 'gbs':
            m = GradientBoostingSurvivalAnalysis(n_estimators=op['trees'], learning_rate=op['eta'],
                                                 max_depth=op['depth'], random_state=seed).fit(a, y)
        elif alg == 'svm':
            m = FastKernelSurvivalSVM(alpha=op['alpha'], kernel=op['kernel'], gamma=op['gamma'] / a.shape[1],
                                      rank_ratio=1., max_iter=1000, tol=1e-5, random_state=seed).fit(a, y)
            # 排序分数经单变量 Cox 映射为时点事件概率
            z = m.predict(a)[:, None]; sc = StandardScaler().fit(z)
            cm = CoxPHSurvivalAnalysis(alpha=1., ties='efron', n_iter=1000).fit(sc.transform(z), y)
            return {'model': m, 'sc': sc, 'cm': cm, 'alg': alg}
        elif alg.startswith('xgb'):
            d = xgb.DMatrix(a)
            par = {'objective': 'survival:cox' if alg == 'xgb_cox' else 'survival:aft', 'tree_method': 'hist',
                   'nthread': 1, 'seed': seed, 'max_depth': op['depth'], 'eta': op['eta'], 'lambda': op['reg'],
                   'subsample': .8, 'colsample_bytree': .8}
            if alg == 'xgb_cox':
                d.set_label(np.where(y['event'], y['time'], -y['time']))
            else:
                par.update(aft_loss_distribution=op['dist'], aft_loss_distribution_scale=op['scale'],
                           base_score=float(np.median(y['time'])))
                d.set_float_info('label_lower_bound', y['time'])
                d.set_float_info('label_upper_bound', np.where(y['event'], y['time'], np.inf))
            m = xgb.train(par, d, num_boost_round=op['trees'], verbose_eval=False)
            pack = {'model': m, 'alg': alg, 'op': op}
            if alg == 'xgb_cox':
                # Breslow 基线累积风险（以训练 margin 中位数为中心）
                r = m.predict(d, output_margin=True); center = float(np.median(r))
                rr = np.exp(np.clip(r - center, -30, 30)); ev = np.unique(y['time'][y['event']])
                inc = np.array([np.sum(y['event'] & (y['time'] == t)) / rr[y['time'] >= t].sum() for t in ev])
                pack.update(center=center, events=ev, ch=np.r_[0., np.cumsum(inc)])
            return pack
        else:
            raise ValueError(alg)
    return {'model': m, 'alg': alg}


def event_prob(pack, a, times=C.HORIZONS):
    """返回 n×len(times) 的累计事件概率 1-S(t)。"""
    m, alg = pack['model'], pack['alg']
    if alg == 'stepcox':
        p = m.predict_proba(a, times)
    elif alg == 'xgb_cox':
        rr = np.exp(np.clip(m.predict(xgb.DMatrix(a), output_margin=True) - pack['center'], -30, 30))
        base = pack['ch'][np.searchsorted(pack['events'], times, side='right')]
        p = -np.expm1(-rr[:, None] * base)
    elif alg == 'xgb_aft':
        z = (np.log(times)[None, :] - m.predict(xgb.DMatrix(a), output_margin=True)[:, None]) / pack['op']['scale']
        p = ndtr(z) if pack['op']['dist'] == 'normal' else expit(z)
    else:
        if alg == 'svm':
            a = pack['sc'].transform(m.predict(a)[:, None]); m = pack['cm']
        p = 1 - np.array([[float(f(t)) for t in times] for f in m.predict_survival_function(a)])
    if not np.isfinite(p).all() or np.any(np.diff(p, axis=1) < -1e-8) or np.any(p < 0) or np.any(p > 1):
        raise ValueError('invalid survival probabilities')
    return p


def used_fields(pack, sources):
    """模型实际用到（非零系数/被树分裂/被 booster 使用）的源字段。"""
    alg, m = pack['alg'], pack['model']
    if alg == 'stepcox':
        return list(m.selected_fields)
    if alg in ('cox', 'ridge'):
        used = np.abs(m.coef_) > 1e-8
    elif alg in ('lasso', 'enet'):
        used = np.any(np.abs(m.coef_) > 1e-8, axis=1)
    elif alg in ('rsf', 'extra', 'gbs'):
        used = np.zeros(len(sources), bool)
        trees = m.estimators_ if alg != 'gbs' else m.estimators_.ravel()
        for t in trees:
            ix = t.tree_.feature; used[ix[ix >= 0]] = True
    elif alg.startswith('xgb'):
        used = np.zeros(len(sources), bool)
        for k in m.get_score(importance_type='weight'):
            used[int(k.lstrip('f'))] = True
    else:
        return list(dict.fromkeys(sources))
    return list(dict.fromkeys(np.asarray(sources)[used]))


# ---------------------------------------------------------------- 再校准
def fit_recalibration(p, wc, wt):
    """以内层 OOF 概率按 IPCW 加权 logistic 拟合共同截距与非负斜率（轻度惩罚）。"""
    good = np.isfinite(p + wc + wt); z = logit(np.clip(p, 1e-6, 1 - 1e-6))
    n = np.maximum(good.sum(axis=0), 1)
    a = np.where(good, wc / n, 0).ravel(); b = np.where(good, wt / n, 0).ravel(); z = np.where(good, z, 0).ravel()
    nh = max(1, int(good.any(axis=0).sum()))

    def loss(v):
        eta = v[0] + v[1] * z; d = ((a + b) * expit(eta) - a) / nh
        f = float(np.sum((a + b) * np.logaddexp(0, eta) - a * eta) / nh + .01 * v[0] ** 2 + .05 * (v[1] - 1) ** 2)
        return f, np.array([d.sum() + .02 * v[0], np.dot(d, z) + .1 * (v[1] - 1)])
    r = minimize(loss, [0., 1.], jac=True, method='L-BFGS-B', bounds=[(-8, 8), (0, 8)])
    if not r.success:
        raise ValueError('calibration failed ' + r.message)
    return r.x


def recalibrate(p, c):
    return expit(c[0] + c[1] * logit(np.clip(p, 1e-6, 1 - 1e-6)))


def predict_bundle(bundle, x, calibrated=True, times=C.HORIZONS):
    """对新数据（DataFrame，43 字段）输出时点事件概率。"""
    a = bundle['encoder'].transform(x, scaled=bundle['fit']['alg'] not in C.TREE_LEARNERS)[:, bundle['mask']]
    p = event_prob(bundle['fit'], a, times)
    return recalibrate(p, bundle['calibration']) if calibrated else p
