"""步骤 7：landmark 敏感性（固定外层 OOF 预测，不重训、不重选）。

在 landmark L（治疗开始后天数）仍在随访的患者中，从 L 重新计时；
评估时点仍为治疗开始后 12/18/24 月（即 L 之后 H−L 天）。
IPCW 权重在每个外层折的 landmark 合格训练患者中重新估计。
L=0 必须与 s04 主表一致（断言）。输出 output/tables/S14_landmark敏感性.csv。
"""
import numpy as np
import pandas as pd
import joblib
import icc_config as C
import icc_metrics as E
from icc_validation import ipcw

LANDMARKS = [0, 42, 63, 90]
MON = [12, 18, 24]


def run(ep, L, y0, oof, main):
    p0 = oof['pred'][ep, C.MAIN[ep]]; f0 = oof['W'][ep]['fold']
    keep = y0['time'] > L
    y = y0[keep].copy(); y['time'] = y['time'] - L
    p, folds = p0[:, keep], f0[:, keep]
    wc, wt = np.zeros_like(p), np.zeros_like(p)
    for r in range(len(p)):
        for k in np.unique(folds[r]):
            te = folds[r] == k
            wc[r, te], wt[r, te] = ipcw(y[~te], y[te], C.HORIZONS - L)
    if L == 0:
        assert np.abs(wc - oof['W'][ep]['wc']).max() < 1e-10 and np.abs(wt - oof['W'][ep]['wt']).max() < 1e-10
    q = E.FoldEvaluator(y, folds, wc, wt, E.bootstrap_weights(len(y)))(p)
    row = dict(endpoint=ep, landmark_days=L, n=int(keep.sum()), excluded=int((~keep).sum()),
               excluded_events=int((y0['event'] & ~keep).sum()), events=int(y['event'].sum()),
               cindex=q['cindex'], mean_auc=q['mean_auc'])
    row['cindex_low'], row['cindex_high'], _ = E.ci(q['boot_cindex'])
    row['mean_auc_low'], row['mean_auc_high'], _ = E.ci(q['boot_mean_auc'])
    for h, mo in enumerate(MON):
        row[f'auc{mo}'] = q['auc'][h]
        row[f'auc{mo}_low'], row[f'auc{mo}_high'], _ = E.ci(q['boot_auc'][:, h])
        row[f'cases{mo}'] = int((wc[0, :, h] > 0).sum()); row[f'controls{mo}'] = int((wt[0, :, h] > 0).sum())
    if L == 0:
        m = main[ep]
        for a, b in [('cindex', 'cindex'), ('cindex_low', 'cindex_low'), ('mean_auc', 'mean_auc')] + \
                    [(f'auc{mo}', f'auc_{mo}m') for mo in MON]:
            assert abs(row[a] - m[b]) < 1e-9, (ep, a, row[a], m[b])
    return row


def main():
    d = joblib.load(C.PRIVATE / 'dataset.joblib'); oof = joblib.load(C.PRIVATE / 'oof.joblib')
    s = pd.read_csv(C.TABLES / 'T2_全部工作流综合性能.csv')
    t = pd.read_csv(C.TABLES / 'T3_全部工作流分时点性能.csv')
    main_ = {}
    for ep in C.OUTCOMES:
        r = s[(s.endpoint == ep) & (s.workflow == C.MAIN[ep])].iloc[0]
        m = dict(cindex=r.cindex, cindex_low=r.cindex_low, mean_auc=r.mean_auc)
        for mo in MON:
            m[f'auc_{mo}m'] = t[(t.endpoint == ep) & (t.workflow == C.MAIN[ep]) & (t.months == mo)].auc.item()
        main_[ep] = m
    rows = [run(ep, L, d['y'][ep], oof, main_) for ep in C.OUTCOMES for L in LANDMARKS]
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / 'S14_landmark敏感性.csv', index=False, encoding='utf-8-sig')
    print(df[['endpoint', 'landmark_days', 'n', 'cindex', 'mean_auc', 'auc12', 'auc18', 'auc24']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
