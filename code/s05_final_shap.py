"""步骤 5：取出全 160 例最终模型（OS: RFE-Cox→XGBoost(Cox)；PFS: Extra survival trees），
计算按源字段分组的介入式概率 SHAP（12/18/24 月校准后事件概率）。

最终模型的配置与再校准参数来自 s02 的 final 任务（全 160 例内层 3 折选择）。
SHAP：每终点固定 32 名背景患者，每名患者 32 对正/反随机排列（64 条路径），
分类字段的哑变量整体替换；可加性误差须 <1e-8，未使用字段贡献须 <1e-12。
输出 PRIVATE/models/{OS,PFS}_main.joblib、PRIVATE/shap_{OS,PFS}.joblib、
output/tables/T6_最终模型.csv、S12_SHAP_{OS,PFS}_43字段.csv、S13_SHAP稳定性.csv。
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import json
import time
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import icc_config as C
import icc_models as M
from s01_data import load

BACKGROUND_N = 32
SHAP_SEED = {'OS': 20261004, 'PFS': 20262004}
MONTHS = [12, 18, 24]
LABELS = {
    '性别': 'Sex', '初治年龄': 'Age', 'ECOG PS': 'ECOG performance status', 'BMI': 'BMI',
    '肝硬化，是1/否0': 'Cirrhosis', 'HBV': 'HBV', 'Anti-HBeAg': 'Anti-HBe', 'Anti-HBcAg': 'Anti-HBc',
    '修_基线CA199': 'CA19-9', '基线CEA（ng/ml，以5.0为界）': 'CEA', 'TBIL(µmol/L，21.0为界)': 'Total bilirubin',
    'DBIL(µmol/L，4.0为界)': 'Direct bilirubin', 'ALT（> 40U/L）': 'ALT', 'AST（> 40U/L）': 'AST',
    'ALB（< 35 g/L）': 'Albumin', '临床分期1，2，3，4': 'Clinical stage', '基线CRP(mg/L)_修centerAandClini': 'CRP',
    '用药_ICI类别': 'ICI class', '用药_化疗骨架': 'Chemotherapy backbone', '用药_靶向类别': 'Targeted agent class',
    '最大径-初始CM': 'Maximum tumor diameter', '影像可疑淋巴结转移-初始-是1/否0': 'Suspected nodal metastasis',
    '靶病灶肝外器官': 'Extrahepatic target organ', '基线靶病灶总和': 'Sum of target diameters',
    '肿瘤数量': 'Tumor number', '卫星结节': 'Satellite nodules', '影像门脉瘤栓': 'Portal vein tumor thrombus',
    '影像大血管侵犯': 'Major vascular invasion', '肿瘤位置(最大病灶)': 'Tumor location', '肝包膜下': 'Subcapsular location',
    '形态规则': 'Regular shape', '边界清': 'Well-defined margin', '瘤周胆管扩张': 'Peritumoral bile duct dilatation',
    '肝包膜皱缩': 'Capsular retraction', '动脉期强化': 'Arterial enhancement', '动脉期瘤周强化': 'Peritumoral arterial enhancement',
    '整体强化模式': 'Overall enhancement pattern', '内部血管': 'Internal vessels', '内部坏死': 'Internal necrosis',
    'CA199_变化率': 'CA19-9 change', 'CEA_变化率': 'CEA change', 'CRP_变化率': 'CRP change',
    '早期RECIST 1.1-PR1': 'Early partial response'}
UNITS = {'初治年龄': 'years', 'BMI': 'kg/m²', '修_基线CA199': 'U/mL', '基线CEA（ng/ml，以5.0为界）': 'ng/mL',
         'TBIL(µmol/L，21.0为界)': 'µmol/L', 'DBIL(µmol/L，4.0为界)': 'µmol/L', 'ALT（> 40U/L）': 'U/L',
         'AST（> 40U/L）': 'U/L', 'ALB（< 35 g/L）': 'g/L', '最大径-初始CM': 'cm', '基线靶病灶总和': 'cm',
         '基线CRP(mg/L)_修centerAandClini': 'mg/L', **{f: '%' for f in C.POST[:3]}}
TRANSLATE = {'男': 'Male', '女': 'Female', '阳性': 'Positive', '阴性': 'Negative', '未知': 'Missing', '是': 'Yes',
             '否': 'No', '无化疗': 'None', '其他化疗': 'Other', '无靶向': 'None', '小分子靶向': 'Small molecule',
             '抗VEGF抗体': 'Anti-VEGF', '其他低频': 'Other (rare)'}
BINARY = {'肝硬化，是1/否0', 'HBV', '影像可疑淋巴结转移-初始-是1/否0'}
LOCATION = {'1': 'Left lobe', '2': 'Right lobe', '3': 'Both lobes', '4': 'Caudate lobe'}


def display_frame(x):
    """把建模尺度还原为原始单位/英文标签，仅用于作图。"""
    out = x.copy()
    for f in C.LOG1P:
        out[f] = np.expm1(pd.to_numeric(out[f]))
    for f in C.POST[:3]:
        v = pd.to_numeric(out[f]); out[f] = 100 * np.sign(v) * np.expm1(abs(v))
    for f in out:
        if f in C.CONTINUOUS:
            continue

        def lab(v, f=f):
            if pd.isna(v):
                return 'Missing'
            v = str(v)
            if f in BINARY:
                return {'0': 'No', '1': 'Yes'}.get(v, v)
            if f == C.POST[3]:
                return {'0': 'Non-PR', '1': 'PR'}.get(v, v)
            if f == '临床分期1，2，3，4':
                return {'1': 'I', '2': 'II', '3': 'III', '4': 'IV'}.get(v, v)
            if f == '肿瘤位置(最大病灶)':
                return LOCATION.get(v, v)
            return TRANSLATE.get(v, v)
        out[f] = out[f].map(lab)
    return out


def final_models():
    x, y = load(); rows = {}
    C.PRIVATE.joinpath('models').mkdir(parents=True, exist_ok=True)
    for ep in C.OUTCOMES:
        t = joblib.load(C.PRIVATE / 'tasks' / f'{ep}_-1_-1.joblib')
        w = C.MAIN[ep]; b = t['bundles'][w]; r = t['results'][w]
        with threadpool_limits(limits=1):
            p = M.predict_bundle(b, x)
        assert np.array_equal(p, r['pred'])
        model = dict(outcome=ep, workflow=w, label=C.label(w), bundle=b, horizons=C.HORIZONS.copy(),
                     train_pred=p, configuration=r['configuration'], option=r['option'])
        joblib.dump(model, C.PRIVATE / 'models' / f'{ep}_main.joblib', compress=3)
        rows[ep] = dict(endpoint=ep, workflow=w, label=C.label(w), configuration=r['configuration'],
                        parameters=json.dumps(r['option'], ensure_ascii=False), retained_fields=r['n_fields'],
                        used_fields=r['n_active_fields'], full_cohort_inner_auc=r['inner_auc'],
                        full_cohort_inner_brier=r['inner_brier'], calibration_intercept=float(r['calibration'][0]),
                        calibration_slope=float(r['calibration'][1]), source_fields='|'.join(r['fields']),
                        used_source_fields='|'.join(r['active_fields']))
        print(ep, w, 'retained', r['n_fields'], 'used', r['n_active_fields'], flush=True)
    C.TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows.values()).to_csv(C.TABLES / 'T6_最终模型.csv', index=False, encoding='utf-8-sig')


def _patient(bundle, xrow, bg, cols, orders):
    """单个患者的 64 条路径边际贡献（返回 32×m×3 样本）。"""
    with threadpool_limits(limits=1):
        m = len(cols); nb = len(bg)
        H = bg[np.repeat(np.arange(nb), 2 * (m + 1))].copy()
        paths = []
        for b in range(nb):
            for d, perm in enumerate((orders[b], orders[b][::-1])):
                off = (2 * b + d) * (m + 1); paths.append(perm)
                for step, j in enumerate(perm):
                    H[off + step + 1:off + m + 1, cols[j]] = xrow[cols[j]]
        pred = M.predict_bundle(bundle, pd.DataFrame(H, columns=C.FIELDS)).reshape(2 * nb, m + 1, 3)
        s = np.zeros((nb, m, 3))
        for k, perm in enumerate(paths):
            s[k // 2, perm] += .5 * np.diff(pred[k], axis=0)
        return s


def shap(ep, jobs=14):
    x, _ = load(); model = joblib.load(C.PRIVATE / 'models' / f'{ep}_main.joblib'); b = model['bundle']
    fields = list(dict.fromkeys(b['fields'])); used = set(b['active_fields']); m = len(fields)
    seed = SHAP_SEED[ep]
    bg_idx = np.random.default_rng(seed).choice(len(x), BACKGROUND_N, replace=False)
    bg = x.iloc[bg_idx].reset_index(drop=True)
    with threadpool_limits(limits=1):
        target = M.predict_bundle(b, x); base = M.predict_bundle(b, bg).mean(axis=0)
    rng = np.random.default_rng(seed + 1)
    orders = [[rng.permutation(m) for _ in range(BACKGROUND_N)] for _ in range(len(x))]   # 逐患者顺序抽取
    cols = [x.columns.get_loc(f) for f in fields]
    xv, bgv = x.to_numpy(dtype=object), bg.to_numpy(dtype=object)
    t0 = time.time()
    S = Parallel(n_jobs=jobs)(delayed(_patient)(b, xv[i], bgv, cols, orders[i]) for i in range(len(x)))
    S = np.stack(S)                                                     # n×32×m×3
    phi = S.mean(axis=1); se = S.std(axis=1, ddof=1) / np.sqrt(BACKGROUND_N)
    h1, h2 = S[:, :BACKGROUND_N // 2].mean(axis=1), S[:, BACKGROUND_N // 2:].mean(axis=1)
    add_err = float(np.max(abs(base + phi.sum(axis=1) - target))); assert add_err < 1e-8, add_err
    unused = [j for j, f in enumerate(fields) if f not in used]
    un_err = float(np.max(abs(phi[:, unused]))) if unused else 0.; assert un_err < 1e-12
    full = np.zeros((len(x), 43, 3)); fse = full.copy()
    for j, f in enumerate(fields):
        full[:, C.FIELDS.index(f)] = phi[:, j]; fse[:, C.FIELDS.index(f)] = se[:, j]
    act = [j for j, f in enumerate(fields) if f in used]; stab = []
    for h, mo in enumerate(MONTHS):
        v1, v2 = np.abs(h1[:, act, h]).mean(0), np.abs(h2[:, act, h]).mean(0); k = min(10, len(act))
        stab.append(dict(outcome=ep, month=mo, importance_rank_correlation=float(spearmanr(v1, v2).statistic),
                         top_k=k, top_k_overlap=len(set(np.argsort(v1)[-k:]) & set(np.argsort(v2)[-k:])) / k,
                         mean_MC_SE_pp=float(100 * se[:, act, h].mean()), max_additivity_error=add_err))
    rows = []
    # 固定排序：模型实际使用字段按三时点平均 |SHAP| 降序（同值按字段顺序）
    order = sorted([j for j, f in enumerate(C.FIELDS) if f in used], key=lambda j: (-abs(full[:, j]).mean(), j))
    rank = {j: k + 1 for k, j in enumerate(order)}
    for j, f in enumerate(C.FIELDS):
        r = dict(outcome=ep, source_field=f, variable=LABELS[f], timing='on-treatment' if f in C.POST else 'baseline',
                 retained=f in fields, structurally_used=f in used, unit=UNITS.get(f, 'category'),
                 rank_mean_three_times=rank.get(j, np.nan),
                 mean_abs_SHAP_equal_three_times_pp=float(100 * abs(full[:, j]).mean()))
        for h, mo in enumerate(MONTHS):
            r[f'mean_abs_SHAP_{mo}m_pp'] = float(100 * abs(full[:, j, h]).mean())
        rows.append(r)
    imp = pd.DataFrame(rows).sort_values(['structurally_used', 'rank_mean_three_times'], ascending=[False, True])
    imp.to_csv(C.TABLES / f'S12_SHAP_{ep}_43字段.csv', index=False, encoding='utf-8-sig')
    examples = []
    for q in (.25, .75):
        i = int(np.argmin(abs(target[:, 2] - np.quantile(target[:, 2], q))))
        examples.append(dict(case=f'{ep}_Q{int(q * 100)}', quantile=q, row=i, prediction=target[i].tolist()))
    joblib.dump(dict(outcome=ep, fields=C.FIELDS, retained_fields=fields, used_fields=[f for f in fields if f in used],
                     phi=full, stderr=fse, base=base, target=target, display=display_frame(x), labels=LABELS,
                     units=UNITS, examples=examples, stability=stab, background_rows=bg_idx,
                     additivity_error=add_err, unused_error=un_err), C.PRIVATE / f'shap_{ep}.joblib', compress=3)
    print(ep, 'SHAP done', round(time.time() - t0), 's; additivity', add_err, flush=True)
    return stab


if __name__ == '__main__':
    final_models()
    stab = shap('OS') + shap('PFS')
    pd.DataFrame(stab).to_csv(C.TABLES / 'S13_SHAP稳定性.csv', index=False, encoding='utf-8-sig')
