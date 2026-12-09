"""步骤 6：同分期探索性验证（固定外层 OOF 风险，不重训主模型）。

问题：在相同临床分期内，主模型的外层预测风险是否仍有区分能力？
  - 分期内（III、IV）时点 AUC / C / Brier，按分期分层的患者 bootstrap 2000 次；
  - 仅分期 Cox 与分期内训练 KM 两个参照（同一 128 例训练折拟合）；
  - 5 次重复平均 12 月 logit 风险（按 IQR 标准化）与 OS/PFS 的 Cox 关联：
      全体按分期分层基线（2 检验 Holm）+ III/IV 期单独（4 检验 Holm），365 天行政删失；
  - 同分期训练集中位数切点、5 次重复多数票分组，KM 描述。
II 期 13 例仅描述。输出 output/tables/stage/ 与 PRIVATE/within_stage.joblib。
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import warnings
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from scipy.stats import norm, chi2
from scipy.optimize import brentq
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.nonparametric import kaplan_meier_estimator, CensoringDistributionEstimator
import icc_config as C
from icc_stepcox import efron_terms

SEED = 2026100521
N_BOOT = 2000
MON = [12, 18, 24]
ROMAN = {2: 'II', 3: 'III', 4: 'IV'}
OUT = C.TABLES / 'stage'
TASKS = C.PRIVATE / 'tasks'


# ---------- 工具 ----------
def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order]).clip(max=1.)
    out = np.empty(m); out[order] = adj
    return out


def pct_ci(a):
    a = np.asarray(a); ok = a[np.isfinite(a)]
    if len(ok) < .95 * len(a):
        return np.nan, np.nan, len(ok)
    lo, hi = np.quantile(ok, [.025, .975])
    return float(lo), float(hi), len(ok)


def stage_bootstrap(stage):
    """各分期内独立多项抽样，保持分期构成不变。"""
    rng = np.random.default_rng(SEED)
    w = np.zeros((N_BOOT, len(stage)))
    for s in (2, 3, 4):
        ix = np.flatnonzero(stage == s)
        w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=N_BOOT)
    return w


def fold_pairs(fold, keep_i, keep_j):
    """同一外层测试折内的 (i, j) 对。"""
    ii, jj = [], []
    for f in np.unique(fold):
        a = np.flatnonzero((fold == f) & keep_i); b = np.flatnonzero((fold == f) & keep_j)
        ii.append(np.repeat(a, len(b))); jj.append(np.tile(b, len(a)))
    return np.concatenate(ii).astype(int), np.concatenate(jj).astype(int)


def subgroup_metrics(p, y, fold, wc, wt, boot, mask):
    """折内配对的 IPCW 时点 AUC、Harrell C（24 月概率排序）与 IPCW Brier；5 次重复等权平均。"""
    p, y, fold, wc, wt, boot = p[:, mask], y[mask], fold[:, mask], wc[:, mask], wt[:, mask], boot[:, mask]
    nr, _, nh = p.shape
    auc, bauc = np.full((nr, nh), np.nan), np.full((nr, nh, N_BOOT), np.nan)
    cidx, bc = np.full(nr, np.nan), np.full((nr, N_BOOT), np.nan)
    t, e = y['time'], y['event']
    for r in range(nr):
        for h in range(nh):
            i, j = fold_pairs(fold[r], wc[r, :, h] > 0, wt[r, :, h] > 0)
            if not len(i):
                continue
            w = wc[r, i, h] * wt[r, j, h]
            d = p[r, i, h] - p[r, j, h]
            win = (d > 0) + .5 * (d == 0)
            bw = boot[:, i] * boot[:, j]
            auc[r, h] = w @ win / w.sum()
            den = bw @ w
            bauc[r, h] = np.divide(bw @ (w * win), den, out=np.full(N_BOOT, np.nan), where=den > 0)
        all_ = np.ones(len(t), bool)
        i, j = fold_pairs(fold[r], all_, all_)
        ok = e[i] & ((t[i] < t[j]) | ((t[i] == t[j]) & ~e[j]))
        i, j = i[ok], j[ok]
        d = p[r, i, -1] - p[r, j, -1]
        win = (d > 1e-8) + .5 * (np.abs(d) <= 1e-8)
        bw = boot[:, i] * boot[:, j]
        cidx[r] = win.mean()
        den = bw.sum(1)
        bc[r] = np.divide(bw @ win, den, out=np.full(N_BOOT, np.nan), where=den > 0)
    loss = wc * (1 - p) ** 2 + wt * p ** 2
    return dict(auc=auc.mean(0), boot_auc=bauc.mean(0).T, repeat_auc=auc,
                cindex=cidx.mean(), boot_cindex=bc.mean(0), repeat_cindex=cidx,
                brier=loss.mean((0, 1)), boot_brier=(boot @ loss.mean(0)) / boot.sum(1)[:, None])


# ---------- 单变量（可分层）Efron Cox ----------
def _strata_terms(x, y, strata, beta):
    ll = u = info = 0.
    for s in np.unique(strata):
        m = strata == s
        if not y['event'][m].any():
            continue
        a, b, c = efron_terms(x[m, None], y[m], np.array([beta]))
        ll += a; u += b[0]; info += c[0, 0]
    return ll, u, info


def cox_1d(score, y, strata=None, horizon=365.):
    """365 天行政删失后的单变量 Cox；以括号区间求得分方程根，避免极端概率导致的牛顿跳步。"""
    ev = y['event'] & (y['time'] <= horizon)
    yy = np.array(list(zip(ev, np.minimum(y['time'], horizon))), dtype=y.dtype)
    x = np.asarray(score, float)
    st = np.zeros(len(x), int) if strata is None else np.asarray(strata)
    u = lambda b: _strata_terms(x, yy, st, b)[1]
    bound = 1.
    while bound <= 32:
        lo, hi = u(-bound), u(bound)
        if np.isfinite([lo, hi]).all() and lo >= 0 and hi <= 0:
            break
        bound *= 2
    if bound > 32:
        raise RuntimeError('Cox score has no root in [-32, 32]')
    beta = float(brentq(u, -bound, bound, xtol=1e-11))
    ll, sc, info = _strata_terms(x, yy, st, beta)
    if not np.isfinite([beta, ll, info]).all() or info <= 0 or abs(sc) > 1e-5:
        raise RuntimeError('Cox fit did not converge')
    se = 1 / np.sqrt(info)
    return dict(n=len(y), events_12m=int(ev.sum()), beta=beta, SE=float(se), HR=float(np.exp(beta)),
                HR_low=float(np.exp(beta - 1.96 * se)), HR_high=float(np.exp(beta + 1.96 * se)),
                p_nominal=float(2 * norm.sf(abs(beta / se))), max_score_error=float(abs(sc)))


def logtime_ph(score, y, stage, beta, horizon=365.):
    """比例风险检验：score × (log t − 均值) 交互项的条件得分检验（分期分层基线）。"""
    tt = np.minimum(y['time'], horizon); ee = y['event'] & (y['time'] <= horizon)
    g0 = float(np.mean(np.log(tt[ee])))
    Ub = Ug = Ibb = Ibg = Igg = 0.
    for s in np.unique(stage):
        for t in np.unique(tt[ee & (stage == s)]):
            xr = score[(stage == s) & (tt >= t)]; xd = score[(stage == s) & ee & (tt == t)]
            k = np.max(beta * xr); wr, wd = np.exp(beta * xr - k), np.exp(beta * xd - k)
            d = len(xd); u = xd.sum(); v = 0.
            for q in range(d):
                f = q / d; den = wr.sum() - f * wd.sum()
                m1 = (wr @ xr - f * (wd @ xd)) / den
                m2 = (wr @ xr ** 2 - f * (wd @ xd ** 2)) / den
                u -= m1; v += m2 - m1 * m1
            g = np.log(t) - g0
            Ub += u; Ug += g * u; Ibb += v; Ibg += g * v; Igg += g * g * v
    ue = Ug - Ibg / Ibb * Ub; ie = Igg - Ibg ** 2 / Ibb
    stat = ue * ue / ie
    return dict(log_time_PH_chi2=float(stat), log_time_PH_p=float(chi2.sf(stat, 1)))


# ---------- 参照模型 ----------
def stage_comparators(y, fold, stage):
    """同一训练折：三水平分期 Cox；各分期训练 KM（非 PH 敏感性参照）。"""
    x = np.column_stack([stage == 3, stage == 4]).astype(float)
    pc, pk, rows = np.empty((5, len(y), 3)), np.empty((5, len(y), 3)), []
    for r in range(5):
        for f in range(5):
            tr, te = fold[r] != f, fold[r] == f
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter('always')
                m = CoxPHSurvivalAnalysis(ties='efron', n_iter=300, tol=1e-10).fit(x[tr], y[tr])
            if got:
                raise RuntimeError('stage Cox warning: ' + '; '.join(str(w.message) for w in got))
            pc[r, te] = np.array([1 - sf(C.HORIZONS) for sf in m.predict_survival_function(x[te])])
            for s in (2, 3, 4):
                ts, sv = kaplan_meier_estimator(y['event'][tr & (stage == s)], y['time'][tr & (stage == s)])
                k = np.searchsorted(ts, C.HORIZONS, side='right') - 1
                pk[r, te & (stage == s)] = 1 - np.where(k >= 0, sv[np.maximum(k, 0)], 1.)
            rows.append(dict(repeat=r, fold=f, n_train=int(tr.sum()), n_test=int(te.sum()),
                             beta_stageIII=float(m.coef_[0]), beta_stageIV=float(m.coef_[1])))
    return pc, pk, rows


def same_stage_ipcw(y, fold, stage):
    """III/IV 期：删失分布仅用同分期训练患者估计（敏感性）。"""
    wc, wt = np.zeros((5, len(y), 3)), np.zeros((5, len(y), 3))
    for r in range(5):
        for f in range(5):
            for s in (3, 4):
                tr = (fold[r] != f) & (stage == s); te = (fold[r] == f) & (stage == s)
                if not te.any():
                    continue
                G = CensoringDistributionEstimator().fit(y[tr])
                for h, t in enumerate(C.HORIZONS):
                    case = te & y['event'] & (y['time'] <= t); ctrl = te & (y['time'] > t)
                    gi = G.predict_proba(y['time'][case]) if case.any() else np.zeros(0)
                    gt = float(G.predict_proba([t])[0])
                    assert gt > 0 and (gi > 0).all()
                    wc[r, case, h] = 1 / gi; wt[r, ctrl, h] = 1 / gt
    return wc, wt


def risk_groups(ep, key, p, stage):
    """切点 = 外层训练集同分期患者 12 月校准风险中位数；5 次重复多数票。"""
    cut = np.empty((5, len(stage)))
    for r in range(5):
        for f in range(5):
            t = joblib.load(TASKS / f'{ep}_{r}_{f}.joblib')
            tr, te = t['train_idx'], t['test_idx']
            res = t['results'][key]
            assert np.allclose(res['pred'], p[r, te], rtol=0, atol=1e-12)
            ptr = res['pred_train'][:, 0]
            for s in (2, 3, 4):
                cut[r, te[stage[te] == s]] = float(np.median(ptr[stage[tr] == s]))
    votes = (p[:, :, 0] >= cut).sum(0)
    return votes >= 3, votes, cut


def km_tables(y, stage, high, ep, variant):
    rows, curves, risk = [], [], []
    for s in (2, 3, 4):
        for g in (0, 1):
            m = (stage == s) & (high == g); yy = y[m]
            ts, sv, ci = kaplan_meier_estimator(yy['event'], yy['time'], conf_type='log-log')
            med = float(ts[np.flatnonzero(sv <= .5)[0]]) if (sv <= .5).any() else np.nan
            row = dict(endpoint=ep, variant=variant, stage=ROMAN[s], risk_group='Higher' if g else 'Lower',
                       n=int(m.sum()), events=int(yy['event'].sum()), median_survival_days=med)
            for h, th in enumerate(C.HORIZONS):
                k = np.searchsorted(ts, th, side='right') - 1
                row[f'S_{MON[h]}m'] = float(sv[k]) if k >= 0 else 1.
                row[f'S_{MON[h]}m_low'] = float(ci[0, k]) if k >= 0 else 1.
                row[f'S_{MON[h]}m_high'] = float(ci[1, k]) if k >= 0 else 1.
            rows.append(row)
            curves += [dict(endpoint=ep, variant=variant, stage=ROMAN[s], risk_group=row['risk_group'],
                            days=a, survival=b, low=c, high=d) for a, b, c, d in zip(ts, sv, ci[0], ci[1])]
            risk += [dict(endpoint=ep, variant=variant, stage=ROMAN[s], risk_group=row['risk_group'], month=mo,
                          n_at_risk=int((yy['time'] >= mo * 365 / 12).sum())) for mo in (0, 6, 12, 18, 24)]
    return rows, curves, risk


def main():
    d = joblib.load(C.PRIVATE / 'dataset.joblib')
    Y, stage = d['y'], d['stage']
    assert {s: int((stage == s).sum()) for s in (2, 3, 4)} == {2: 13, 3: 82, 4: 65}
    oof = joblib.load(C.PRIVATE / 'oof.joblib')
    boot = stage_bootstrap(stage)
    OUT.mkdir(parents=True, exist_ok=True)
    support, metrics, repeats, assoc, km, curves, risk, fits, groups = [], [], [], [], [], [], [], [], []
    cache, patient, ph = {}, {}, {}
    for ep in C.OUTCOMES:
        y, W = Y[ep], oof['W'][ep]
        fold, wc, wt = W['fold'], W['wc'], W['wt']
        assert (W['coverage'] == 1).all()
        for s in (2, 3, 4):
            m = stage == s
            for mo, t in zip(MON, C.HORIZONS):
                support.append(dict(endpoint=ep, stage=ROMAN[s], n=int(m.sum()), total_events=int(y['event'][m].sum()),
                                    months=mo, cases=int((m & y['event'] & (y['time'] <= t)).sum()),
                                    controls=int((m & (y['time'] > t)).sum()),
                                    early_censored=int((m & ~y['event'] & (y['time'] <= t)).sum())))
        pc, pk, fr = stage_comparators(y, fold, stage)
        fits += [dict(endpoint=ep, **r) for r in fr]
        swc, swt = same_stage_ipcw(y, fold, stage)
        variants = {'Main_selected': oof['pred'][ep, C.MAIN[ep]], 'Original_AUTO': oof['pred'][ep, C.AUTO],
                    'Stage_only_Cox': pc, 'Stage_specific_KM': pk}
        for v, p in variants.items():
            assert p.shape == (5, 160, 3) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            for s in (0, 3, 4):
                mask = np.ones(160, bool) if s == 0 else stage == s
                scope = 'All160' if s == 0 else ROMAN[s]
                ev = subgroup_metrics(p, y, fold, wc, wt, boot, mask); cache[ep, v, scope] = ev
                for h, mo in enumerate(MON):
                    for met in ('auc', 'brier'):
                        lo, hi, nv = pct_ci(ev['boot_' + met][:, h])
                        metrics.append(dict(endpoint=ep, variant=v, scope=scope, metric=met, months=mo,
                                            n=int(mask.sum()), estimate=float(ev[met][h]), low=lo, high=hi,
                                            bootstrap_valid=nv, weights='original all-training IPCW'))
                    repeats += [dict(endpoint=ep, variant=v, scope=scope, repeat=r + 1, months=mo,
                                     AUC=float(ev['repeat_auc'][r, h])) for r in range(5)]
                lo, hi, nv = pct_ci(ev['boot_cindex'])
                metrics.append(dict(endpoint=ep, variant=v, scope=scope, metric='cindex', months=np.nan,
                                    n=int(mask.sum()), estimate=float(ev['cindex']), low=lo, high=hi,
                                    bootstrap_valid=nv, weights='Harrell full follow-up, 24m probability ordering'))
                if v in ('Main_selected', 'Original_AUTO') and s:
                    sv = subgroup_metrics(p, y, fold, swc, swt, boot, mask)
                    for h, mo in enumerate(MON):
                        lo, hi, nv = pct_ci(sv['boot_auc'][:, h])
                        metrics.append(dict(endpoint=ep, variant=v, scope=scope, metric='auc', months=mo,
                                            n=int(mask.sum()), estimate=float(sv['auc'][h]), low=lo, high=hi,
                                            bootstrap_valid=nv, weights='same-stage training IPCW sensitivity'))
            if v not in ('Main_selected', 'Original_AUTO'):
                continue
            mean12 = p[:, :, 0].mean(0)
            zr = logit(np.clip(mean12, 1e-6, 1 - 1e-6))
            iqr = float(np.subtract(*np.quantile(zr, [.75, .25])))
            z = (zr - np.median(zr)) / iqr
            for s in (0, 3, 4):
                mask = np.ones(160, bool) if s == 0 else stage == s
                fit = cox_1d(z[mask], y[mask], strata=stage[mask] if s == 0 else None)
                assoc.append(dict(endpoint=ep, variant=v, scope='Stage_stratified_All160' if s == 0 else ROMAN[s],
                                  horizon_months=12, logit_risk_IQR=iqr, **fit))
            ph[f'{ep}|{v}'] = logtime_ph(z, y, stage, assoc[-3]['beta'])
            for r in range(5):
                zr_r = (logit(np.clip(p[r, :, 0], 1e-6, 1 - 1e-6)) - np.median(zr)) / iqr
                for s in (0, 3, 4):
                    mask = np.ones(160, bool) if s == 0 else stage == s
                    fit = cox_1d(zr_r[mask], y[mask], strata=stage[mask] if s == 0 else None)
                    repeats.append(dict(endpoint=ep, variant=v, scope='Stage_stratified_All160' if s == 0 else ROMAN[s],
                                        repeat=r + 1, months=12, AUC=np.nan, HR_per_meanrisk_IQR=fit['HR'],
                                        p_nominal=fit['p_nominal']))
            high, votes, cut = risk_groups(ep, C.MAIN[ep] if v == 'Main_selected' else C.AUTO, p, stage)
            for s in (2, 3, 4):
                m = stage == s
                groups.append(dict(endpoint=ep, variant=v, stage=ROMAN[s], n=int(m.sum()),
                                   higher_group_n=int(high[m].sum()), lower_group_n=int((~high[m]).sum()),
                                   five_of_five_agree_n=int(((votes == 0) | (votes == 5))[m].sum()),
                                   four_or_five_agree_n=int(((votes <= 1) | (votes >= 4))[m].sum()),
                                   borderline_three_vs_two_n=int(((votes == 2) | (votes == 3))[m].sum())))
            a, b, c = km_tables(y, stage, high, ep, v); km += a; curves += b; risk += c
            patient[ep, v] = dict(probability=p, stage=stage, y=y, high_group=high, mean_12m_probability=mean12,
                                  logit_risk_per_IQR=z, training_same_stage_12m_cut=cut, high_vote_count=votes)
        print(ep, 'within-stage done', flush=True)

    A = pd.DataFrame(assoc); A['p_Holm_within_analysis_family'] = np.nan; A['testing_family'] = ''
    for v in ('Main_selected', 'Original_AUTO'):
        for fam, scopes in (('2 endpoint primary conditional tests', ['Stage_stratified_All160']),
                            ('4 stage-endpoint supportive conditional tests', ['III', 'IV'])):
            ix = A.variant.eq(v) & A.scope.isin(scopes)
            A.loc[ix, 'p_Holm_within_analysis_family'] = holm(A.loc[ix, 'p_nominal'])
            A.loc[ix, 'testing_family'] = fam
    delta = []
    for ep in C.OUTCOMES:
        for comp in ('Stage_only_Cox', 'Stage_specific_KM'):
            base = cache[ep, comp, 'All160']
            for v in ('Main_selected', 'Original_AUTO'):
                mod = cache[ep, v, 'All160']
                for h, mo in enumerate(MON):
                    for met in ('auc', 'brier'):
                        lo, hi, nv = pct_ci(mod['boot_' + met][:, h] - base['boot_' + met][:, h])
                        delta.append(dict(endpoint=ep, variant=v, comparator=comp, metric=met, months=mo,
                                          difference=float(mod[met][h] - base[met][h]), low=lo, high=hi, bootstrap_valid=nv))
                lo, hi, nv = pct_ci(mod['boot_cindex'] - base['boot_cindex'])
                delta.append(dict(endpoint=ep, variant=v, comparator=comp, metric='cindex', months=np.nan,
                                  difference=float(mod['cindex'] - base['cindex']), low=lo, high=hi, bootstrap_valid=nv))
    tables = {'Table01_原始分期与时点支持': support, 'Table02_分期内区分能力与删失敏感性': metrics,
              'Table03_连续风险与分期内关联': A, 'Table04_模型较仅分期参照的配对差值': delta,
              'Table05_同分期高低风险生存描述': km, 'Table06_五重复敏感性': repeats,
              'Table07_KM曲线与区间数据': curves, 'Table08_KM在险人数': risk,
              'Table09_分期参照逐折拟合': fits, 'Table10_风险分组重复一致性': groups}
    # 核心汇总：III/IV 期主模型 12/18 月 AUC（原始全训练 IPCW）+ 一年时点支持
    sup, met = pd.DataFrame(support), pd.DataFrame(metrics)
    core = []
    for ep in C.OUTCOMES:
        for st in ('III', 'IV'):
            s12 = sup[(sup.endpoint == ep) & (sup.stage == st) & (sup.months == 12)].iloc[0]
            z = met[(met.endpoint == ep) & (met.variant == 'Main_selected') & (met.scope == st) & (met.metric == 'auc')
                    & (met.weights == 'original all-training IPCW')].set_index('months')
            row = {'终点': ep, '原始分期': st, '人数': int(s12.n), '一年内事件': int(s12.cases),
                   '一年对照': int(s12.controls), '一年提前删失': int(s12.early_censored)}
            for mo in (12, 18):
                row[f'{mo}月AUC'] = z.loc[mo, 'estimate']
                row[f'{mo}月条件区间下界'] = z.loc[mo, 'low']; row[f'{mo}月条件区间上界'] = z.loc[mo, 'high']
            sig12, sig18 = row['12月条件区间下界'] > .5, row['18月条件区间下界'] > .5
            row['结论'] = ('有较强内部区分信号' if sig12 and sig18 else
                         '一年有内部区分信号，18月较不确定' if sig12 else '未获得明确区分支持')
            row['性质'] = '探索性；固定留出预测的条件推断；未验证临床效用'
            core.append(row)
    tables = {'Table00_同分期核心结果': core, **tables}
    for stem, df in tables.items():
        pd.DataFrame(df).to_csv(OUT / f'{stem}.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([dict(key=k, **v) for k, v in ph.items()]).to_csv(OUT / 'PH_logtime检验.csv', index=False, encoding='utf-8-sig')
    joblib.dump(dict(patient_data=patient, metric_bootstrap=cache), C.PRIVATE / 'within_stage.joblib', compress=3)
    print(A[['endpoint', 'variant', 'scope', 'HR', 'HR_low', 'HR_high', 'p_Holm_within_analysis_family']].to_string(index=False))


if __name__ == '__main__':
    main()
