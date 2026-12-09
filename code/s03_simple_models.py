"""步骤 3：8 个对照与基线基准模型，与主流程共用外层/内层折、IPCW 与再校准。

包含：
  1. ALB_margin_score：ALB<35 g/L + 边界不清 计 0–2 分（内部低维参照）
  2. Early_PR：早期 PR 单变量
  3. UniTop5_Ridge：折内单变量 LR 排名前 5 个源字段 + ridge Cox（α 内层选择）
  4. UniTop10_Ridge：折内单变量 LR 排名前 10 个源字段 + ridge Cox（α 内层选择）
  5. ALBI_score：外源既定连续 ALBI 评分 = 0.66*log10(TBIL[µmol/L]) - 0.085*ALB[g/L]
  6. ALBI_ECOG_CA199：外源临床组合 ALBI + ECOG PS + log1p(基线CA19-9) + ridge Cox
  7. Pretreat39_Main：仅用 39 个治疗前基线变量（Day-0 零保证时间偏倚）重拟合主工作流族
  8. Pretreat39_Top10_Ridge：仅用 39 个治疗前基线变量的折内单变量前 10 + ridge Cox
输出 PRIVATE/simple.joblib。
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from threadpoolctl import threadpool_limits
import icc_config as C
import icc_models as M
import icc_validation as V
from icc_stepcox import univariable_lr
from s01_data import load

SIMPLE = [
    'ALB_margin_score',
    'Early_PR',
    'UniTop5_Ridge',
    'UniTop10_Ridge',
    'ALBI_score',
    'ALBI_ECOG_CA199',
    'Pretreat39_Main',
    'Pretreat39_Top10_Ridge',
]
ALPHAS = [.1, 10., 1000.]
ALB = 'ALB（< 35 g/L）'
TBIL = 'TBIL(µmol/L，21.0为界)'
CA199 = '修_基线CA199'
ECOG = 'ECOG PS'
MARGIN = '边界清'
PR = '早期RECIST 1.1-PR1'
PRE39 = C.FIELDS[:-4]


class FixedClinicalDesign:
    """固定临床公式设计矩阵：训练集中位数/众数填补后标准化。"""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, X):
        if self.kind == 'ALB_margin_score':
            self.cols = [ALB, MARGIN]
        elif self.kind == 'Early_PR':
            self.cols = [PR]
        elif self.kind == 'ALBI_score':
            self.cols = [ALB, TBIL]
        elif self.kind == 'ALBI_ECOG_CA199':
            self.cols = [ALB, TBIL, ECOG, CA199]
        else:
            raise ValueError(self.kind)
        self.fill = {}
        for f in self.cols:
            v = pd.to_numeric(X[f], errors='raise')
            self.fill[f] = float(v.median()) if f in C.CONTINUOUS else float(v.mode().iloc[0])
        self.scaler = StandardScaler().fit(self.values(X))
        return self

    def values(self, X):
        g = lambda f: pd.to_numeric(X[f], errors='raise').fillna(self.fill[f]).to_numpy(float)
        if self.kind == 'ALB_margin_score':
            z = ((g(ALB) < 35).astype(float) + (g(MARGIN) == 0).astype(float))[:, None]
        elif self.kind == 'Early_PR':
            z = g(PR)[:, None]
        elif self.kind == 'ALBI_score':
            # 注意 s01_data 中 TBIL 已做 log1p 变换，此处还原为原始 µmol/L 计算标准 ALBI
            tbil_umol = np.clip(np.expm1(g(TBIL)), 0.1, None)
            albi = 0.66 * np.log10(tbil_umol) - 0.085 * g(ALB)
            z = albi[:, None]
        elif self.kind == 'ALBI_ECOG_CA199':
            tbil_umol = np.clip(np.expm1(g(TBIL)), 0.1, None)
            albi = 0.66 * np.log10(tbil_umol) - 0.085 * g(ALB)
            z = np.column_stack([albi, g(ECOG), g(CA199)])
        return z

    def transform(self, X, scaled=True):
        return self.scaler.transform(self.values(X)) if scaled else self.values(X)


def ranked(enc, a, y):
    rows = [r for r in univariable_lr(a, y, enc.groups) if r['status'] == 'ok']
    return [r['field'] for r in sorted(rows, key=lambda r: (r['p'], r['order']))]


def ridge_prob(a, b, y, alpha, seed):
    if a.shape[1] == 0 or np.all(np.std(a, axis=0) <= 1e-10):
        return None, np.tile(V.km_event_prob(y), (len(b), 1))
    fit = M.fit_learner('ridge', {'alpha': alpha}, a, y, seed)
    return fit, M.event_prob(fit, b)


def design(m, train, test, enc=None, a=None, b=None, order=None, enc39=None, a39=None, b39=None, order39=None):
    if m in ('ALB_margin_score', 'Early_PR', 'ALBI_score', 'ALBI_ECOG_CA199'):
        f = FixedClinicalDesign(m).fit(train)
        return f.transform(train), f.transform(test), f.cols
    if m in ('UniTop5_Ridge', 'UniTop10_Ridge'):
        fields = order[:5 if m == 'UniTop5_Ridge' else 10]
        mk = np.isin(enc.sources, fields)
        return a[:, mk], b[:, mk], fields
    if m == 'Pretreat39_Top10_Ridge':
        fields = order39[:10]
        mk = np.isin(enc39.sources, fields)
        return a39[:, mk], b39[:, mk], fields
    raise ValueError(m)


def _rfe_cox_path(enc, a, y_sub):
    src = enc.sources
    fields = list(dict.fromkeys(src))
    remain, path = fields.copy(), {}
    while len(remain) >= 2:
        path[len(remain)] = remain.copy()
        if len(remain) == 2:
            break
        cols = np.isin(src, remain); s = src[cols]
        m = None
        for alpha in [10., 100.]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    m = CoxPHSurvivalAnalysis(alpha=alpha, ties='efron', n_iter=500).fit(a[:, cols], y_sub)
                break
            except Exception:
                pass
        if m is None:
            raise ValueError('ridge-Cox RFE ranking failed')
        imp = {f: float(np.sqrt(np.mean(m.coef_[s == f] ** 2))) for f in remain}
        drop = min(remain, key=lambda f: (imp[f], fields.index(f)))
        remain.remove(drop)
    return path, len(fields)


def _fast_mat(enc, a, rawa, b, rawb, y_sub, op, rfe_cache=None):
    if op['selector'] == 'All':
        mk = np.ones(len(enc.sources), bool)
    elif op['selector'] == 'RFE_Cox':
        if rfe_cache is not None and 'RFE_Cox' in rfe_cache:
            path, nf = rfe_cache['RFE_Cox']
        else:
            path, nf = _rfe_cox_path(enc, a, y_sub)
            if rfe_cache is not None:
                rfe_cache['RFE_Cox'] = (path, nf)
        keep = path[min(int(op['subset']), nf)]
        mk = np.isin(enc.sources, list(keep))
    elif op['selector'] in ('LASSO', 'ENet'):
        m = M.coxnet_at(a, y_sub, 1. if op['selector'] == 'LASSO' else .5, float(op['subset']))
        keep = set(enc.sources[np.abs(m.coef_[:, 0]) > 1e-8])
        mk = np.isin(enc.sources, list(keep))
        if not mk.any():
            raise ValueError('empty selected set')
    else:
        raise ValueError(op['selector'])
    tree = op['algorithm'] in C.TREE_LEARNERS
    return mk, (rawa if tree else a)[:, mk], (rawb if tree else b)[:, mk]


def _fit_pre39_main(outcome, train_pre, test_pre, yy, wc, wt, ifold, seed):
    """在 39 个治疗前基线变量上，按完全相同的内层 3 折规则拟合主工作流族（OS: RFE_Cox->xgb_cox; PFS: All->extra）。"""
    wf = C.MAIN[outcome]
    ops = M.REGISTRY[wf]
    n = len(train_pre)
    oof_p = np.full((n, len(ops), 3), np.nan)
    nfield = np.full((3, len(ops)), np.nan)
    for k, (it, iv) in enumerate(V.inner_folds(yy, seed)):
        enc = M.FoldEncoder().fit(train_pre.iloc[it])
        a, b = enc.transform(train_pre.iloc[it]), enc.transform(train_pre.iloc[iv])
        rawa, rawb = enc.transform(train_pre.iloc[it], False), enc.transform(train_pre.iloc[iv], False)
        mcache, rfe_cache, memo = {}, {}, {}
        for j, op in enumerate(ops):
            try:
                mkey = (op['selector'], op['subset'])
                if mkey not in mcache:
                    mcache[mkey] = _fast_mat(enc, a, rawa, b, rawb, yy[it], op, rfe_cache)
                mk, aa, bb = mcache[mkey]
                fkey = (mk.tobytes(), json.dumps({q: v for q, v in op.items() if q not in ('selector', 'subset')}, sort_keys=True))
                if fkey not in memo:
                    fit = M.fit_learner(op['algorithm'], op, aa, yy[it], seed + k)
                    memo[fkey] = (M.event_prob(fit, bb), len(list(dict.fromkeys(enc.sources[mk]))))
                oof_p[iv, j], nfield[k, j] = memo[fkey]
            except Exception:
                pass
    enc_full = M.FoldEncoder().fit(train_pre)
    a_f, b_f = enc_full.transform(train_pre), enc_full.transform(test_pre)
    rawa_f, rawb_f = enc_full.transform(train_pre, False), enc_full.transform(test_pre, False)
    rfe_full = {}
    sc = {j: V.auc_brier(oof_p[:, j], wc, wt, ifold) if np.isfinite(oof_p[:, j]).all() else (np.nan, np.nan)
          for j in range(len(ops))}
    cnt = {j: float(np.nanmean(nfield[:, j])) for j in range(len(ops))}
    left = list(sc); chosen = None
    while any(np.isfinite(sc[j][0]) for j in left):
        j = V.pick(sc, left, cnt)
        try:
            mk, aa, bb = _fast_mat(enc_full, a_f, rawa_f, b_f, rawb_f, yy, ops[j], rfe_full)
            fit = M.fit_learner(ops[j]['algorithm'], ops[j], aa, yy, seed)
            raw = M.event_prob(fit, bb)
            cal = M.fit_recalibration(oof_p[:, j], wc, wt)
            fields = list(dict.fromkeys(enc_full.sources[mk]))
            chosen = j
            break
        except Exception:
            left.remove(j)
    assert chosen is not None, ('Pretreat39_Main failed', outcome)
    return dict(pred=M.recalibrate(raw, cal), raw=raw, fields=fields, n_fields=len(fields), configuration=chosen)


def task(outcome, rep, fold, tr, te, final=False):
    with threadpool_limits(limits=1):
        x, y = load(); y = y[outcome]
        train, test, yy = x.iloc[tr], x.iloc[te], y[tr]
        train_pre, test_pre = train[PRE39], test[PRE39]
        seed = V.task_seed(outcome, rep, fold, final); n = len(train)
        ridge_Like = [m for m in SIMPLE if m != 'Pretreat39_Main']
        single_alpha = {'ALB_margin_score', 'Early_PR', 'ALBI_score'}
        opts = {m: ([1.] if m in single_alpha else ALPHAS) for m in ridge_Like}
        oof = {m: np.full((n, len(opts[m]), 3), np.nan) for m in ridge_Like}
        cnt = {m: np.zeros((3, len(opts[m]))) for m in ridge_Like}
        wc, wt, ifold = np.zeros((n, 3)), np.zeros((n, 3)), np.full(n, -1)
        for k, (it, iv) in enumerate(V.inner_folds(yy, seed)):
            wc[iv], wt[iv] = V.ipcw(yy[it], yy[iv]); ifold[iv] = k
            enc = M.FoldEncoder().fit(train.iloc[it])
            a, b = enc.transform(train.iloc[it]), enc.transform(train.iloc[iv])
            order = ranked(enc, a, yy[it])
            enc39 = M.FoldEncoder().fit(train_pre.iloc[it])
            a39, b39 = enc39.transform(train_pre.iloc[it]), enc39.transform(train_pre.iloc[iv])
            order39 = ranked(enc39, a39, yy[it])
            for m in ridge_Like:
                aa, bb, fields = design(m, train.iloc[it], train.iloc[iv], enc, a, b, order, enc39, a39, b39, order39)
                for j, al in enumerate(opts[m]):
                    try:
                        oof[m][iv, j] = ridge_prob(aa, bb, yy[it], al, seed + k)[1]; cnt[m][k, j] = len(fields)
                    except Exception:
                        pass
        enc = M.FoldEncoder().fit(train)
        a, b = enc.transform(train), enc.transform(test)
        order = ranked(enc, a, yy)
        enc39 = M.FoldEncoder().fit(train_pre)
        a39, b39 = enc39.transform(train_pre), enc39.transform(test_pre)
        order39 = ranked(enc39, a39, yy)
        res = {}
        for m in ridge_Like:
            aa, bb, fields = design(m, train, test, enc, a, b, order, enc39, a39, b39, order39)
            sc = {j: V.auc_brier(oof[m][:, j], wc, wt, ifold) for j in range(len(opts[m]))}
            left = list(sc); chosen = None
            while any(np.isfinite(sc[j]).all() for j in left):
                j = V.pick(sc, left, {q: cnt[m][:, q].mean() for q in left})
                try:
                    _, raw = ridge_prob(aa, bb, yy, opts[m][j], seed)
                    cal = M.fit_recalibration(oof[m][:, j], wc, wt); chosen = j; break
                except Exception:
                    left.remove(j)
            assert chosen is not None, (outcome, rep, fold, m)
            res[m] = dict(pred=M.recalibrate(raw, cal), raw=raw, fields=fields, n_fields=len(fields), alpha=opts[m][chosen])
        res['Pretreat39_Main'] = _fit_pre39_main(outcome, train_pre, test_pre, yy, wc, wt, ifold, seed)
        owc, owt = V.ipcw(yy, y[te])
        return dict(outcome=outcome, repeat=rep, fold=fold, test_idx=te, results=res, wc=owc, wt=owt)


def main(jobs=12):
    x, y = load(); tasks = []
    for o in C.OUTCOMES:
        tasks += [(o, r, f, tr, te) for r, f, tr, te in V.outer_folds(x, y[o])]
    out = Parallel(n_jobs=jobs)(delayed(task)(*t) for t in tasks)
    pred = {(o, m): np.full((5, len(x), 3), np.nan) for o in C.OUTCOMES for m in SIMPLE}
    nfields_map = {(o, m): [] for o in C.OUTCOMES for m in SIMPLE}
    for r in out:
        for m, v in r['results'].items():
            pred[(r['outcome'], m)][r['repeat'], r['test_idx']] = v['pred']
            nfields_map[(r['outcome'], m)].append(v['n_fields'])
    assert all(np.isfinite(v).all() for v in pred.values())
    med_fields = {k: float(np.median(v)) for k, v in nfields_map.items()}
    joblib.dump(dict(pred=pred, models=SIMPLE, median_fields=med_fields), C.PRIVATE / 'simple.joblib', compress=3)
    print('simple & revision comparators done:', SIMPLE)


if __name__ == '__main__':
    main()
