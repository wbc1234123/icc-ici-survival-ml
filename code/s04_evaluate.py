"""步骤 4：外层 OOF 性能评估（全部 47+1 工作流、AUTO、8 个简单/外源/纯基线基准模型）。

输出 output/tables：
  T2_全部工作流综合性能.csv、T3_全部工作流分时点性能.csv、
  T4_主模型与对照.csv、T5_主模型配对差值.csv、S09_校准分组.csv、S10_DCA.csv、S11_各重复AUC.csv
以及 PRIVATE/metrics.joblib（含 bootstrap 重抽样与 ROC 曲线，供作图）。
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
import joblib
import icc_config as C
import icc_metrics as E
from icc_models import REGISTRY
from s01_data import load
from s03_simple_models import SIMPLE

MON = [12, 18, 24]
SIMPLE_FIELDS = {
    'ALB_margin_score': 2.,
    'Early_PR': 1.,
    'UniTop5_Ridge': 5.,
    'UniTop10_Ridge': 10.,
    'ALBI_score': 2.,
    'ALBI_ECOG_CA199': 4.,
    'Pretreat39_Main': 39.,
    'Pretreat39_Top10_Ridge': 10.,
}


def save(df, stem):
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f'{stem}.csv', index=False, encoding='utf-8-sig')


def main():
    _, y = load()
    oof = joblib.load(C.PRIVATE / 'oof.joblib'); simple = joblib.load(C.PRIVATE / 'simple.joblib')
    pred = dict(oof['pred']); pred.update(simple['pred'])
    med_map = simple.get('median_fields', {})
    sel = pd.read_csv(C.TABLES / 'S01_外层各折入选配置.csv')
    mult = E.bootstrap_weights(160)
    metrics, summary, details, repeats, roc, calrows, dcarows = {}, [], [], [], {}, [], []
    for ep in C.OUTCOMES:
        W = oof['W'][ep]
        ev = E.FoldEvaluator(y[ep], W['fold'], W['wc'], W['wt'], mult)
        ref = ev(W['reference'])                                   # 训练集 KM 参照
        names = list(REGISTRY) + [C.AUTO] + SIMPLE
        for w in names:
            p = pred[(ep, w)]
            if not np.isfinite(p).all():
                summary.append(dict(endpoint=ep, workflow=w, label=C.label(w), complete=False,
                                    coverage=float(np.isfinite(p).mean())))
                continue
            q = ev(p); metrics[(ep, w)] = q
            s = sel[(sel.outcome == ep) & (sel.workflow == w)]
            mf = float(s.n_fields.median()) if len(s) else med_map.get((ep, w), SIMPLE_FIELDS.get(w, np.nan))
            row = dict(endpoint=ep, workflow=w, label=C.label(w), complete=True,
                       mean_auc=q['mean_auc'], cindex=q['cindex'], uno_c=q['uno_c'], mean_brier=q['mean_brier'],
                       median_fields=mf,
                       mean_training_cindex=float(s.train_cindex.mean()) if len(s) else np.nan)
            for m in ['mean_auc', 'cindex', 'uno_c', 'mean_brier']:
                lo, hi, _ = E.ci(q['boot_' + m]); row.update({m + '_low': lo, m + '_high': hi})
            summary.append(row)
            for h, (day, mo) in enumerate(zip(C.HORIZONS, MON)):
                lo, hi, _ = E.ci(q['boot_auc'][:, h]); bl, bh, _ = E.ci(q['boot_brier'][:, h])
                cal = np.array([E.calibration_line(p[r, :, h], W['wc'][r, :, h], W['wt'][r, :, h]) for r in range(5)])
                details.append(dict(endpoint=ep, workflow=w, label=C.label(w), months=mo, days=day,
                                    auc=q['auc'][h], auc_low=lo, auc_high=hi, brier=q['brier'][h], brier_low=bl,
                                    brier_high=bh, reference_brier=ref['brier'][h],
                                    brier_skill=1 - q['brier'][h] / ref['brier'][h],
                                    calibration_intercept=np.nanmean(cal[:, 0]), calibration_slope=np.nanmean(cal[:, 1])))
                repeats += [dict(endpoint=ep, workflow=w, months=mo, repeat=r, auc=q['repeat_auc'][r, h]) for r in range(5)]
                if w in (C.MAIN[ep], C.AUTO) or (ep == 'PFS' and w == C.PFS_ALT) or w in SIMPLE:
                    rx, ry = E.roc_mixture(p[:, :, h], W['wc'][:, :, h], W['wt'][:, :, h], W['fold'])
                    assert abs(np.trapezoid(ry, rx) - q['auc'][h]) < 1e-10
                    roc[(ep, w, day)] = (rx, ry)
                    calrows += [dict(endpoint=ep, workflow=w, months=mo, **g)
                                for g in E.calibration_tertiles(p[:, :, h], W['wc'][:, :, h], W['wt'][:, :, h])]
                    dcarows += [dict(endpoint=ep, workflow=w, months=mo, **g)
                                for g in E.net_benefit(p[:, :, h], W['wc'][:, :, h], W['wt'][:, :, h])]
        print('evaluated', ep, flush=True)
    sdf, ddf = pd.DataFrame(summary), pd.DataFrame(details)
    reg = set(REGISTRY) - {'UniCox_StepBackward'}
    for ep in C.OUTCOMES:
        ix = (sdf.endpoint == ep) & sdf.workflow.isin(reg) & sdf.complete
        sdf.loc[ix, 'candidate_auc_rank'] = sdf.loc[ix, 'mean_auc'].rank(method='min', ascending=False)
        sdf.loc[ix, 'candidate_c_rank'] = sdf.loc[ix, 'cindex'].rank(method='min', ascending=False)

    paired = []
    for ep in C.OUTCOMES:
        q = metrics[(ep, C.MAIN[ep])]
        for rival in ([C.PFS_ALT] if ep == 'PFS' else []) + [C.AUTO] + SIMPLE:
            t = metrics[(ep, rival)]
            base = dict(endpoint=ep, comparison=f'{C.label(C.MAIN[ep])} minus {C.label(rival)}', reference=rival)
            for m in ['mean_auc', 'cindex', 'uno_c', 'mean_brier']:
                lo, hi, _ = E.ci(q['boot_' + m] - t['boot_' + m])
                paired.append(dict(**base, metric=m, difference=q[m] - t[m], low=lo, high=hi))
            for h, mo in enumerate(MON):
                for m in ['auc', 'brier']:
                    lo, hi, _ = E.ci(q['boot_' + m][:, h] - t['boot_' + m][:, h])
                    paired.append(dict(**base, metric=f'{m}_{mo}m', difference=q[m][h] - t[m][h], low=lo, high=hi))
    save(sdf, 'T2_全部工作流综合性能'); save(ddf, 'T3_全部工作流分时点性能')
    keep = [(ep, w) for ep in C.OUTCOMES for w in [C.MAIN[ep]] + ([C.PFS_ALT] if ep == 'PFS' else []) + [C.AUTO] + SIMPLE]
    save(pd.concat([sdf[(sdf.endpoint == e) & (sdf.workflow == w)] for e, w in keep]), 'T4_主模型与对照')
    save(pd.DataFrame(paired), 'T5_主模型配对差值')
    save(pd.DataFrame([dict(endpoint=ep, months=mo, days=int(t), n=len(y[ep]),
                            events=int((y[ep]['event'] & (y[ep]['time'] <= t)).sum()),
                            controls=int((y[ep]['time'] > t).sum()),
                            censored_before_horizon=int((~y[ep]['event'] & (y[ep]['time'] <= t)).sum()))
                       for ep in C.OUTCOMES for mo, t in zip(MON, C.HORIZONS)]), 'S02_各时点事件与对照支持')
    cal, dca = pd.DataFrame(calrows), pd.DataFrame(dcarows)
    save(cal, 'S09_校准分组'); save(dca, 'S10_DCA'); save(pd.DataFrame(repeats), 'S11_各重复AUC')
    joblib.dump(dict(metrics=metrics, mult=mult, roc=roc, summary=sdf, details=ddf, paired=pd.DataFrame(paired),
                     calibration=cal, dca=dca), C.PRIVATE / 'metrics.joblib', compress=3)
    for ep in C.OUTCOMES:
        r = sdf[(sdf.endpoint == ep) & (sdf.workflow == C.MAIN[ep])].iloc[0]
        print(ep, C.label(C.MAIN[ep]), 'C', round(r.cindex, 4), 'meanAUC', round(r.mean_auc, 4),
              'Brier', round(r.mean_brier, 4), 'C rank', r.candidate_c_rank, 'AUC rank', r.candidate_auc_rank)


if __name__ == '__main__':
    main()
