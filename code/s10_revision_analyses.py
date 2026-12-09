"""步骤 10：补充敏感性、地标重拟合、特征稳定性与跨中心验证分析。

生成：
  - R1_S6A_landmark累计排除与删失统计.csv
  - R1_S6B_重拟合条件地标_43vs39.csv + R1_S6B_重拟合配对差值.csv
  - R1_S7_双中心基线与结局对照.csv
  - R1_S8_分子标志物子集与培米替尼.csv
  - R1_S9_25折特征入选频次.csv
  - R1_S10_留一中心验证_LOCO.csv
  - R1_Stage_WholeCohort_KM.csv
"""
import json
import os
import warnings
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu, chi2_contingency, fisher_exact, chi2
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import kaplan_meier_estimator
from threadpoolctl import threadpool_limits
import icc_config as C
import icc_models as M
import icc_validation as V
import icc_metrics as E
from s01_data import load
from s05_final_shap import LABELS
from s09_table1 import NAME, UNIT, LEVEL, CODE_LEVEL, YES_NO, median_months

PRE39 = C.FIELDS[:-4]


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


def _one_lm_fold(X_df, y_ep, outcome, wf_name, horizons, rep, fold, tr, te):
    with threadpool_limits(limits=1):
        ops = M.REGISTRY[wf_name]
        yy = y_ep[tr]; seed = V.task_seed(outcome, rep, fold, False)
        train, test = X_df.iloc[tr], X_df.iloc[te]
        oof_in = np.full((len(tr), len(ops), len(horizons)), np.nan)
        nf_in = np.full((3, len(ops)), np.nan)
        wc, wt, ifold = np.zeros((len(tr), len(horizons))), np.zeros((len(tr), len(horizons))), np.full(len(tr), -1, int)
        for k, (it, iv) in enumerate(V.inner_folds(yy, seed)):
            wc[iv], wt[iv] = V.ipcw(yy[it], yy[iv], horizons); ifold[iv] = k
            enc = M.FoldEncoder().fit(train.iloc[it])
            a, b = enc.transform(train.iloc[it]), enc.transform(train.iloc[iv])
            rawa, rawb = enc.transform(train.iloc[it], False), enc.transform(train.iloc[iv], False)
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
                        memo[fkey] = (M.event_prob(fit, bb, horizons), len(dict.fromkeys(enc.sources[mk])))
                    oof_in[iv, j], nf_in[k, j] = memo[fkey]
                except Exception:
                    pass
        scores = {j: V.auc_brier(oof_in[:, j], wc, wt, ifold) if np.isfinite(oof_in[:, j]).all() else (np.nan, np.nan)
                  for j in range(len(ops))}
        counts = {j: float(np.nanmean(nf_in[:, j])) for j in range(len(ops))}
        enc = M.FoldEncoder().fit(train)
        a, b = enc.transform(train), enc.transform(test)
        rawa, rawb = enc.transform(train, False), enc.transform(test, False)
        rfe_full = {}
        left = list(scores); chosen = None
        while any(np.isfinite(scores[j][0]) for j in left):
            j = V.pick(scores, left, counts)
            try:
                mk, aa, bb = _fast_mat(enc, a, rawa, b, rawb, yy, ops[j], rfe_full)
                fit = M.fit_learner(ops[j]['algorithm'], ops[j], aa, yy, seed)
                raw_p = M.event_prob(fit, bb, horizons)
                cal = M.fit_recalibration(oof_in[:, j], wc, wt)
                p_te = M.recalibrate(raw_p, cal)
                nf_sel = len(dict.fromkeys(enc.sources[mk]))
                chosen = j; break
            except Exception:
                left.remove(j)
        assert chosen is not None
        owc, owt = V.ipcw(yy, y_ep[te], horizons)
        return rep, fold, te, p_te, owc, owt, nf_sel


def _run_wf_cv_custom_horizons(X_df, y_ep, outcome, wf_name, horizons):
    n = len(X_df)
    horizons = np.asarray(horizons, float)
    pred = np.full((5, n, len(horizons)), np.nan)
    wc_all = np.full((5, n, len(horizons)), np.nan)
    wt_all = np.full((5, n, len(horizons)), np.nan)
    fold_all = np.full((5, n), -1, int)
    folds_list = list(V.outer_folds(X_df, y_ep))
    out_list = Parallel(n_jobs=16)(
        delayed(_one_lm_fold)(X_df, y_ep, outcome, wf_name, horizons, rep, fold, tr, te)
        for rep, fold, tr, te in folds_list
    )
    n_fields_selected = []
    for rep, fold, te, p_te, owc, owt, nf_sel in out_list:
        pred[rep, te] = p_te
        wc_all[rep, te], wt_all[rep, te] = owc, owt
        fold_all[rep, te] = fold
        n_fields_selected.append(nf_sel)

    old_h = C.HORIZONS.copy()
    C.HORIZONS = horizons.copy()
    ev = E.FoldEvaluator(y_ep, fold_all, wc_all, wt_all, E.bootstrap_weights(n))
    res = ev(pred)
    C.HORIZONS = old_h
    res['median_fields'] = float(np.median(n_fields_selected))
    return res


def run_landmarks_and_s6():
    X, Y = load()
    X39 = X[PRE39].copy()
    s6a_rows, s6b_rows, s6b_diff_rows = [], [], []
    for ep in C.OUTCOMES:
        y0 = Y[ep]
        wf = C.MAIN[ep]
        for L in [0, 42, 63, 90]:
            keep = y0['time'] > L
            excl_ev = int((y0['event'] & ~keep).sum())
            excl_cen = int((~y0['event'] & ~keep).sum())
            s6a_rows.append(dict(
                endpoint=ep, landmark_days=L, n_remaining=int(keep.sum()),
                excluded_total=int((~keep).sum()), excluded_events=excl_ev,
                excluded_censored=excl_cen, events_remaining=int(y0['event'][keep].sum())
            ))
            y_sub = y0[keep].copy()
            y_sub['time'] = y_sub['time'] - L
            hz = C.HORIZONS - L
            q43 = _run_wf_cv_custom_horizons(X.loc[keep].reset_index(drop=True), y_sub, ep, wf, hz)
            q39 = _run_wf_cv_custom_horizons(X39.loc[keep].reset_index(drop=True), y_sub, ep, wf, hz)
            for tag, q in [('43_Baseline_plus_Dynamic', q43), ('39_Pretreatment_only', q39)]:
                cl, ch, _ = E.ci(q['boot_cindex'])
                al, ah, _ = E.ci(q['boot_mean_auc'])
                bl, bh, _ = E.ci(q['boot_mean_brier'])
                row = dict(
                    endpoint=ep, landmark_days=L, model_set=tag, workflow=C.label(wf),
                    n=int(keep.sum()), events=int(y_sub['event'].sum()),
                    median_fields=q['median_fields'],
                    cindex=q['cindex'], cindex_low=cl, cindex_high=ch,
                    mean_auc=q['mean_auc'], mean_auc_low=al, mean_auc_high=ah,
                    mean_brier=q['mean_brier'], mean_brier_low=bl, mean_brier_high=bh,
                )
                for h, mo in enumerate([12, 18, 24]):
                    hl, hh, _ = E.ci(q['boot_auc'][:, h])
                    row[f'auc{mo}'] = q['auc'][h]
                    row[f'auc{mo}_low'], row[f'auc{mo}_high'] = hl, hh
                s6b_rows.append(row)
            # Paired difference: 43 minus 39 at common landmark L
            for met, k1 in [('cindex', 'cindex'), ('mean_auc', 'mean_auc'), ('mean_brier', 'mean_brier')]:
                dl, dh, _ = E.ci(q43['boot_' + k1] - q39['boot_' + k1])
                s6b_diff_rows.append(dict(
                    endpoint=ep, landmark_days=L, metric=met,
                    diff_43_minus_39=float(q43[k1] - q39[k1]), low=dl, high=dh
                ))
    pd.DataFrame(s6a_rows).to_csv(C.TABLES / 'R1_S6A_landmark累计排除与删失统计.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(s6b_rows).to_csv(C.TABLES / 'R1_S6B_重拟合条件地标_43vs39.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(s6b_diff_rows).to_csv(C.TABLES / 'R1_S6B_重拟合配对差值.csv', index=False, encoding='utf-8-sig')
    print('Landmark S6A & S6B done')


def _logrank_2group(t, e, g):
    O = Ex = Vv = 0.
    for u in np.unique(t[e]):
        at = t >= u; n = at.sum(); n1 = (at & g).sum()
        d = ((t == u) & e).sum(); d1 = ((t == u) & e & g).sum()
        O += d1; Ex += d * n1 / n
        if n > 1:
            Vv += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    x2 = (O - Ex) ** 2 / Vv if Vv > 0 else 0.
    return float(chi2.sf(x2, 1))


def run_centre_comparison_and_loco():
    raw = pd.read_excel(C.RAW, sheet_name='数据')
    X, Y = load()
    ctr = raw['center'].astype(str).str.strip().to_numpy()
    mA, mB = ctr == 'centerA', ctr == 'centerB'
    assert mA.sum() == 92 and mB.sum() == 68

    # First-assessment timing distribution
    if '首次评估间隔天数' in raw.columns:
        s_fd = pd.to_numeric(raw['首次评估间隔天数'], errors='coerce')
        is_first_scan = s_fd.notna()
        first_days = s_fd[is_first_scan].to_numpy(float)
    else:
        best_cyc = raw['最佳RECIST 1.1-周期'].astype(str).str.strip()
        dt_start = pd.to_datetime(raw['治疗开始时间'])
        dt_best = pd.to_datetime(raw['最佳疗效达到疗程日期'], errors='coerce')
        is_first_scan = best_cyc.isin(['SD-2', 'PR-2', 'PD-2', '2', 'SD-1', 'PR-1']) & dt_best.notna()
        first_days = (dt_best[is_first_scan] - dt_start[is_first_scan]).dt.days.to_numpy(float)
    pd.DataFrame([dict(
        n_direct_first_scan=int(is_first_scan.sum()), pct=float(100 * is_first_scan.mean()),
        median_days=float(np.median(first_days)), q25_days=float(np.quantile(first_days, 0.25)),
        q75_days=float(np.quantile(first_days, 0.75)), min_days=float(first_days.min()), max_days=float(first_days.max())
    )]).to_csv(C.TABLES / 'R1_首评时间分布统计.csv', index=False, encoding='utf-8-sig')

    # Supplementary Table S7A: Centre A vs Centre B comparison
    rows = [dict(section='Cohort', variable='Patients, n', overall='160', centre_A='92', centre_B='68', p_value='—')]
    for ep in C.OUTCOMES:
        t, e = Y[ep]['time'], Y[ep]['event']
        p_lr = _logrank_2group(t, e, mA)
        rows.append(dict(
            section='Outcomes', variable=f'{ep} events, n (%)',
            overall=f"{e.sum()} ({100*e.mean():.1f}%)",
            centre_A=f"{e[mA].sum()} ({100*e[mA].mean():.1f}%)",
            centre_B=f"{e[mB].sum()} ({100*e[mB].mean():.1f}%)",
            p_value=f"{p_lr:.3f}" if p_lr >= 0.001 else "<0.001"
        ))
        rows.append(dict(
            section='Outcomes', variable=f'Median {ep}, months (KM)',
            overall=median_months(t, e), centre_A=median_months(t[mA], e[mA]),
            centre_B=median_months(t[mB], e[mB]), p_value='—'
        ))
        if ep == 'OS':
            rows.append(dict(
                section='Outcomes', variable='Median follow-up, months (reverse KM)',
                overall=median_months(t, e, True), centre_A=median_months(t[mA], e[mA], True),
                centre_B=median_months(t[mB], e[mB], True), p_value='—'
            ))

    for f in C.FIELDS:
        v = X[f]
        sec = 'Early on-treatment' if f in C.POST else 'Baseline / treatment'
        if f in C.CONTINUOUS:
            vn = pd.to_numeric(v)
            if f in C.LOG1P:
                vn = np.expm1(vn)
            elif f in C.POST[:3]:
                vn = 100 * np.sign(vn) * np.expm1(np.abs(vn))
            va, vb = vn[mA].dropna(), vn[mB].dropna()
            pval = mannwhitneyu(va, vb, alternative='two-sided').pvalue
            fmt_med = lambda s: f"{s.median():.1f} ({s.quantile(.25):.1f}–{s.quantile(.75):.1f})"
            rows.append(dict(
                section=sec, variable=f"{NAME[f]}, {UNIT[f]}, median (IQR)",
                overall=fmt_med(vn.dropna()), centre_A=fmt_med(va), centre_B=fmt_med(vb),
                p_value=f"{pval:.3f}" if pval >= 0.001 else "<0.001"
            ))
        else:
            # Categorical contingency test (excluding Missing if possible, or across observed levels)
            obs = v.dropna()
            ct = pd.crosstab(v.fillna('Missing'), np.where(mA, 'A', 'B'))
            if ct.shape[0] == 2 and ct.shape[1] == 2:
                pval = fisher_exact(ct.to_numpy())[1]
            elif ct.shape[0] >= 2:
                pval = chi2_contingency(ct.to_numpy())[1]
            else:
                pval = 1.0
            p_str = f"{pval:.3f}" if pval >= 0.001 else "<0.001"
            first_lv = True
            for lv in v.value_counts(dropna=False).sort_index().index:
                s = str(lv)
                lab = ('Missing' if pd.isna(lv) else CODE_LEVEL[f].get(s, s) if f in CODE_LEVEL
                       else YES_NO[s] if s in YES_NO else LEVEL.get(s, s))
                ka = int(((v.isna() if pd.isna(lv) else v == lv) & mA).sum())
                kb = int(((v.isna() if pd.isna(lv) else v == lv) & mB).sum())
                ko = ka + kb
                rows.append(dict(
                    section=sec, variable=f"{NAME[f]}: {lab}, n (%)",
                    overall=f"{ko} ({100*ko/160:.1f}%)",
                    centre_A=f"{ka} ({100*ka/92:.1f}%)",
                    centre_B=f"{kb} ({100*kb/68:.1f}%)",
                    p_value=p_str if first_lv else ''
                ))
                first_lv = False
    pd.DataFrame(rows).to_csv(C.TABLES / 'R1_S7_双中心基线与结局对照.csv', index=False, encoding='utf-8-sig')

    # Supplementary Table S8: Bidirectional LOCO
    loco_rows = []
    tbil = pd.to_numeric(raw['TBIL(µmol/L，21.0为界)']).to_numpy(float)
    alb = pd.to_numeric(raw['ALB（< 35 g/L）']).to_numpy(float)
    albi = 0.66 * np.log10(np.clip(tbil, 0.1, None)) - 0.085 * alb
    ecog = pd.to_numeric(raw['ECOG PS']).to_numpy(float)
    lnca = np.log1p(pd.to_numeric(raw['修_基线CA199']).to_numpy(float))
    am = (alb < 35).astype(float) + (pd.to_numeric(raw['边界清']).to_numpy(float) == 0).astype(float)

    for dir_label, tr_mask, te_mask in [
        ('Train Centre A (n=92) -> Test Centre B (n=68)', mA, mB),
        ('Train Centre B (n=68) -> Test Centre A (n=92)', mB, mA),
    ]:
        tr_idx, te_idx = np.flatnonzero(tr_mask), np.flatnonzero(te_mask)
        for ep in C.OUTCOMES:
            yy_tr, yy_te = Y[ep][tr_idx], Y[ep][te_idx]
            owc, owt = V.ipcw(yy_tr, yy_te)

            def _eval_loco_pred(p_te, risk_1d, model_lbl):
                c_val = float(concordance_index_censored(yy_te['event'], yy_te['time'], risk_1d, tied_tol=1e-8)[0])
                rng = np.random.default_rng(C.SEED)
                bc, ba12, bmb = [], [], []
                for _ in range(1000):
                    bi = rng.integers(0, len(te_idx), len(te_idx))
                    if yy_te['event'][bi].sum() > 2:
                        bc.append(float(concordance_index_censored(yy_te['event'][bi], yy_te['time'][bi], risk_1d[bi], tied_tol=1e-8)[0]))
                    if p_te is not None:
                        n12, d12 = V.auc_terms(p_te[bi, 0], owc[bi, 0], owt[bi, 0])
                        if d12 > 0:
                            ba12.append(n12 / d12)
                        loss_b = owc[bi] * (1 - p_te[bi]) ** 2 + owt[bi] * p_te[bi] ** 2
                        bmb.append(float(loss_b.mean()))
                cl, ch = np.quantile(bc, [.025, .975])
                auc12 = a12l = a12h = mb = mbl = mbh = np.nan
                if p_te is not None:
                    n12, d12 = V.auc_terms(p_te[:, 0], owc[:, 0], owt[:, 0])
                    auc12 = n12 / d12 if d12 > 0 else np.nan
                    if len(ba12) > 900:
                        a12l, a12h = np.quantile(ba12, [.025, .975])
                    mb = float((owc * (1 - p_te) ** 2 + owt * p_te ** 2).mean())
                    mbl, mbh = np.quantile(bmb, [.025, .975])
                loco_rows.append(dict(
                    direction=dir_label, endpoint=ep, model=model_lbl,
                    n_train=len(tr_idx), train_events=int(yy_tr['event'].sum()),
                    n_test=len(te_idx), test_events=int(yy_te['event'].sum()),
                    cindex=c_val, cindex_low=float(cl), cindex_high=float(ch),
                    auc_12m=float(auc12), auc_12m_low=float(a12l), auc_12m_high=float(a12h),
                    mean_brier=float(mb), mean_brier_low=float(mbl), mean_brier_high=float(mbh),
                ))

            # 1) Primary 43-var, 2) Pretreat 39-var Main, 3) All -> ridge
            for wf, use_39, lbl in [
                (C.MAIN[ep], False, f"Primary ({C.label(C.MAIN[ep])})"),
                (C.MAIN[ep], True, f"Pretreatment-only 39 vars ({C.label(C.MAIN[ep])})"),
                ('All -> ridge', False, 'All + Ridge Cox'),
            ]:
                X_use = X[PRE39] if use_39 else X
                train, test = X_use.iloc[tr_idx], X_use.iloc[te_idx]
                seed = V.task_seed(ep, 0, 0, False)
                ops = M.REGISTRY[wf]
                oof_in = np.full((len(tr_idx), len(ops), 3), np.nan)
                nf_in = np.full((3, len(ops)), np.nan)
                wc, wt, ifold = np.zeros((len(tr_idx), 3)), np.zeros((len(tr_idx), 3)), np.full(len(tr_idx), -1, int)
                for k, (it, iv) in enumerate(V.inner_folds(yy_tr, seed)):
                    wc[iv], wt[iv] = V.ipcw(yy_tr[it], yy_tr[iv]); ifold[iv] = k
                    enc = M.FoldEncoder().fit(train.iloc[it])
                    a, b = enc.transform(train.iloc[it]), enc.transform(train.iloc[iv])
                    rawa, rawb = enc.transform(train.iloc[it], False), enc.transform(train.iloc[iv], False)
                    mcache, rfe_cache, memo = {}, {}, {}
                    for j, op in enumerate(ops):
                        try:
                            mkey = (op['selector'], op['subset'])
                            if mkey not in mcache:
                                mcache[mkey] = _fast_mat(enc, a, rawa, b, rawb, yy_tr[it], op, rfe_cache)
                            mk, aa, bb = mcache[mkey]
                            fkey = (mk.tobytes(), json.dumps({q: v for q, v in op.items() if q not in ('selector', 'subset')}, sort_keys=True))
                            if fkey not in memo:
                                fit = M.fit_learner(op['algorithm'], op, aa, yy_tr[it], seed + k)
                                memo[fkey] = (M.event_prob(fit, bb), len(dict.fromkeys(enc.sources[mk])))
                            oof_in[iv, j], nf_in[k, j] = memo[fkey]
                        except Exception:
                            pass
                scores = {j: V.auc_brier(oof_in[:, j], wc, wt, ifold) if np.isfinite(oof_in[:, j]).all() else (np.nan, np.nan)
                          for j in range(len(ops))}
                counts = {j: float(np.nanmean(nf_in[:, j])) for j in range(len(ops))}
                j_best = V.pick(scores, list(scores), counts)
                enc = M.FoldEncoder().fit(train)
                a, b = enc.transform(train), enc.transform(test)
                rawa, rawb = enc.transform(train, False), enc.transform(test, False)
                rfe_full = {}
                mk, aa, bb = _fast_mat(enc, a, rawa, b, rawb, yy_tr, ops[j_best], rfe_full)
                fit = M.fit_learner(ops[j_best]['algorithm'], ops[j_best], aa, yy_tr, seed)
                raw_p = M.event_prob(fit, bb)
                cal = M.fit_recalibration(oof_in[:, j_best], wc, wt)
                p_te = M.recalibrate(raw_p, cal)
                _eval_loco_pred(p_te, p_te[:, 2], lbl)

            # 4) ALB_margin_score & 5) ALBI_score & 6) ALBI+ECOG+CA199 fitted on Train Centre
            for m_arr, m_lbl in [
                (am[:, None], 'Albumin + margin score (0–2)'),
                (albi[:, None], 'ALBI score (continuous)'),
                (np.column_stack([albi, ecog, lnca]), 'ALBI + ECOG + CA19-9'),
            ]:
                sc_m = StandardScaler().fit(m_arr[tr_idx])
                aa_m, bb_m = sc_m.transform(m_arr[tr_idx]), sc_m.transform(m_arr[te_idx])
                fit_m = M.fit_learner('ridge', {'alpha': 1.0}, aa_m, yy_tr, C.SEED)
                p_m = M.event_prob(fit_m, bb_m)
                _eval_loco_pred(p_m, p_m[:, 2], m_lbl)

    pd.DataFrame(loco_rows).to_csv(C.TABLES / 'R1_S10_留一中心验证_LOCO.csv', index=False, encoding='utf-8-sig')
    print('Centre comparison S7 & LOCO S10 done')


def run_molecular_and_stage_km():
    raw = pd.read_excel(C.RAW, sheet_name='数据')
    _, Y = load()

    # Molecular subset S8
    pemi_n = int(raw['抗血管/靶向药物'].astype(str).str.contains('培米替尼').sum())
    mmr = raw['MMR'].dropna().astype(str).str.strip()
    mmr = mmr[~mmr.isin(['NA', 'nan', 'None', ''])]
    mss = raw['MSS'].dropna().astype(str).str.strip()
    mss = mss[~mss.isin(['NA', 'nan', 'None', ''])]
    pdl1_num = pd.to_numeric(raw['PD-L1（22C3）（CPS）'], errors='coerce').dropna()
    pdl1_ge1 = int((pdl1_num >= 1).sum())
    tmb_num = pd.to_numeric(raw['TMB'], errors='coerce').dropna()
    tmb_ge10 = int((tmb_num >= 10).sum())
    kras = raw['KRAS'].dropna().astype(str).str.strip()
    kras = kras[~kras.isin(['NA', 'nan', 'None', ''])]
    kras_mut = int((~kras.isin(['0', '0.0', '野生型', '阴性', 'WT'])).sum())

    mol_rows = [
        dict(marker='Concomitant pemigatinib use', tested_n=160, missing_pct='0.0%',
             result_summary=f"{pemi_n}/160 ({100*pemi_n/160:.1f}%) received sintilimab + pemigatinib"),
        dict(marker='Mismatch repair (IHC, MMR)', tested_n=len(mmr), missing_pct=f"{100*(1-len(mmr)/160):.1f}%",
             result_summary=f"pMMR: {int((mmr == 'pMMR').sum())}/{len(mmr)} (100.0%); dMMR: 0/{len(mmr)} (0.0%)"),
        dict(marker='Microsatellite instability (MSI)', tested_n=len(mss), missing_pct=f"{100*(1-len(mss)/160):.1f}%",
             result_summary=f"MSS: {int((mss == 'MSS').sum())}/{len(mss)} (100.0%); MSI-H: 0/{len(mss)} (0.0%)"),
        dict(marker='PD-L1 (22C3) CPS', tested_n=len(pdl1_num), missing_pct=f"{100*(1-len(pdl1_num)/160):.1f}%",
             result_summary=f"CPS >= 1: {pdl1_ge1}/{len(pdl1_num)} ({100*pdl1_ge1/len(pdl1_num):.1f}%); median CPS {pdl1_num.median():.1f} (IQR {pdl1_num.quantile(.25):.1f}–{pdl1_num.quantile(.75):.1f}, range {pdl1_num.min():.0f}–{pdl1_num.max():.0f})"),
        dict(marker='Tumour mutational burden (TMB, mut/Mb)', tested_n=len(tmb_num), missing_pct=f"{100*(1-len(tmb_num)/160):.1f}%",
             result_summary=f"TMB >= 10 mut/Mb: {tmb_ge10}/{len(tmb_num)} ({100*tmb_ge10/len(tmb_num):.1f}%); median {tmb_num.median():.1f} (IQR {tmb_num.quantile(.25):.1f}–{tmb_num.quantile(.75):.1f}, range {tmb_num.min():.1f}–{tmb_num.max():.1f})"),
        dict(marker='KRAS mutation status', tested_n=len(kras), missing_pct=f"{100*(1-len(kras)/160):.1f}%",
             result_summary=f"Mutated: {kras_mut}/{len(kras)} ({100*kras_mut/len(kras):.1f}%); wild-type: {len(kras)-kras_mut}/{len(kras)} ({100*(len(kras)-kras_mut)/len(kras):.1f}%)"),
        dict(marker='FGFR2 fusions / rearrangements', tested_n=0, missing_pct='100.0% (not systematically recorded)',
             result_summary='Not captured as a structured field in the two-centre database'),
        dict(marker='IDH1 / IDH2 mutations', tested_n=0, missing_pct='100.0% (not systematically recorded)',
             result_summary='Not captured as a structured field in the two-centre database'),
    ]
    pd.DataFrame(mol_rows).to_csv(C.TABLES / 'R1_S8_分子标志物子集与培米替尼.csv', index=False, encoding='utf-8-sig')

    # Whole-cohort AJCC 8th-edition Stage KM (Stage II, III, IV) + global 3-group log-rank test
    stage = pd.to_numeric(raw['临床分期1，2，3，4']).astype(int).to_numpy()
    st_rows = []
    for ep in C.OUTCOMES:
        y = Y[ep]
        t, e = y['time'], y['event']
        # 3-group log-rank chi2 (df = 2)
        groups = [2, 3, 4]
        O_vec = np.zeros(3); E_vec = np.zeros(3); V_mat = np.zeros((3, 3))
        for u in np.unique(t[e]):
            at = t >= u; n_at = float(at.sum())
            d = float(((t == u) & e).sum())
            n_g = np.array([float((at & (stage == g)).sum()) for g in groups])
            d_g = np.array([float(((t == u) & e & (stage == g)).sum()) for g in groups])
            O_vec += d_g
            p_g = n_g / n_at
            E_vec += d * p_g
            if n_at > 1:
                factor = d * (n_at - d) / (n_at - 1)
                V_mat += factor * (np.diag(p_g) - np.outer(p_g, p_g))
        diff2 = (O_vec - E_vec)[:2]
        chi2_3g = float(diff2 @ np.linalg.inv(V_mat[:2, :2]) @ diff2)
        p_3g = float(chi2.sf(chi2_3g, 2))

        for s_num, s_rom in [(2, 'II'), (3, 'III'), (4, 'IV')]:
            m = stage == s_num
            ts, sv, ci = kaplan_meier_estimator(e[m], t[m], conf_type='log-log')
            med_m = float(ts[sv <= .5][0] / 30.4375) if (sv <= .5).any() else np.nan
            row = dict(endpoint=ep, stage=s_rom, n=int(m.sum()), events=int(e[m].sum()),
                       median_months=med_m, global_logrank_chi2=chi2_3g, global_logrank_p=p_3g)
            for mo, day in [(12, 365.), (18, 548.), (24, 730.)]:
                k = np.searchsorted(ts, day, side='right') - 1
                row[f'S_{mo}m'] = float(sv[k]) if k >= 0 else 1.0
                row[f'S_{mo}m_low'] = float(ci[0, k]) if k >= 0 else 1.0
                row[f'S_{mo}m_high'] = float(ci[1, k]) if k >= 0 else 1.0
            for tk in [0, 6, 12, 18, 24]:
                row[f'at_risk_{tk}m'] = int((t[m] >= tk * 30.4375).sum()) if tk else int(m.sum())
            st_rows.append(row)
    pd.DataFrame(st_rows).to_csv(C.TABLES / 'R1_Stage_WholeCohort_KM.csv', index=False, encoding='utf-8-sig')
    print('Molecular S8 & Whole-cohort Stage KM done')


def run_25fold_selection_frequency():
    sel = pd.read_csv(C.TABLES / 'S01_外层各折入选配置.csv')
    rows = []
    for j, f in enumerate(C.FIELDS):
        row = dict(order=j + 1, source_field=f, variable=LABELS[f],
                   timing='early on-treatment' if f in C.POST else 'pretreatment')
        for ep in C.OUTCOMES:
            for wf_key, col_tag in [(C.MAIN[ep], f'{ep}_primary'), (C.AUTO, f'{ep}_AUTO')]:
                sub = sel[(sel.outcome == ep) & (sel.workflow == wf_key)]
                assert len(sub) == 25, (ep, wf_key, len(sub))
                n_ret = sum(f in str(s).split('|') for s in sub['fields'])
                n_act = sum(f in str(s).split('|') for s in sub['active_fields'])
                row[f'{col_tag}_retained_n'] = int(n_ret)
                row[f'{col_tag}_retained_pct'] = round(100 * n_ret / 25, 1)
                row[f'{col_tag}_used_n'] = int(n_act)
                row[f'{col_tag}_used_pct'] = round(100 * n_act / 25, 1)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(
        ['OS_primary_retained_n', 'OS_primary_used_n', 'PFS_primary_used_n', 'order'],
        ascending=[False, False, False, True]
    )
    df.to_csv(C.TABLES / 'R1_S9_25折特征入选频次.csv', index=False, encoding='utf-8-sig')
    print('25-fold selection frequency S9 done')


if __name__ == '__main__':
    import sys
    if '--only-s9' in sys.argv:
        run_25fold_selection_frequency()
    else:
        run_landmarks_and_s6()
        run_centre_comparison_and_loco()
        run_molecular_and_stage_km()
        if (C.TABLES / 'S01_外层各折入选配置.csv').exists():
            run_25fold_selection_frequency()
