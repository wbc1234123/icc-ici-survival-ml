"""步骤 9：Table 1 全队列基线特征与结局（直接由 s01 数据集生成，不含患者标识）。
连续变量：中位数（IQR），原始单位；分类变量：n (%)，缺失单列；中位随访 = 反向 KM。
输出 output/tables/T1_全队列特征与结局.csv。"""
import numpy as np
import pandas as pd
import joblib
from sksurv.nonparametric import kaplan_meier_estimator
import icc_config as C

NAME = {
    '性别': 'Sex', '初治年龄': 'Age', 'ECOG PS': 'ECOG PS', 'BMI': 'BMI', '肝硬化，是1/否0': 'Cirrhosis', 'HBV': 'HBV',
    'Anti-HBeAg': 'Anti-HBe', 'Anti-HBcAg': 'Anti-HBc', '修_基线CA199': 'CA19-9', '基线CEA（ng/ml，以5.0为界）': 'CEA',
    'TBIL(µmol/L，21.0为界)': 'Total bilirubin', 'DBIL(µmol/L，4.0为界)': 'Direct bilirubin', 'ALT（> 40U/L）': 'ALT',
    'AST（> 40U/L）': 'AST', 'ALB（< 35 g/L）': 'Albumin', '临床分期1，2，3，4': 'Clinical stage',
    '基线CRP(mg/L)_修centerAandClini': 'CRP', '用药_ICI类别': 'ICI class', '用药_化疗骨架': 'Chemotherapy backbone',
    '用药_靶向类别': 'Targeted agent class', '最大径-初始CM': 'Maximum diameter',
    '影像可疑淋巴结转移-初始-是1/否0': 'Suspicious lymph nodes', '靶病灶肝外器官': 'Extrahepatic target organ',
    '基线靶病灶总和': 'Sum of target diameters', '肿瘤数量': 'Tumor multiplicity', '卫星结节': 'Satellite nodules',
    '影像门脉瘤栓': 'Portal vein tumor thrombus', '影像大血管侵犯': 'Major vascular invasion',
    '肿瘤位置(最大病灶)': 'Tumor location', '肝包膜下': 'Subcapsular location', '形态规则': 'Regular shape',
    '边界清': 'Well-defined margin', '瘤周胆管扩张': 'Peritumoral bile duct dilation', '肝包膜皱缩': 'Capsular retraction',
    '动脉期强化': 'Arterial enhancement', '动脉期瘤周强化': 'Peritumoral arterial enhancement',
    '整体强化模式': 'Overall enhancement pattern', '内部血管': 'Internal vessels', '内部坏死': 'Necrosis',
    'CA199_变化率': 'CA19-9 change rate', 'CEA_变化率': 'CEA change rate', 'CRP_变化率': 'CRP change rate',
    '早期RECIST 1.1-PR1': 'PR after two cycles'}
UNIT = {'初治年龄': 'years', 'BMI': 'kg/m²', 'ALB（< 35 g/L）': 'g/L', '最大径-初始CM': 'cm', '基线靶病灶总和': 'cm',
        '修_基线CA199': 'U/mL', '基线CEA（ng/ml，以5.0为界）': 'ng/mL', '基线CRP(mg/L)_修centerAandClini': 'mg/L',
        'TBIL(µmol/L，21.0为界)': 'µmol/L', 'DBIL(µmol/L，4.0为界)': 'µmol/L', 'ALT（> 40U/L）': 'U/L', 'AST（> 40U/L）': 'U/L',
        **{f: '%' for f in C.POST[:3]}}
LEVEL = {'男': 'Male', '女': 'Female', '阳性': 'Positive', '阴性': 'Negative', '是': 'Yes', '否': 'No',
         '无化疗': 'No chemotherapy', '其他化疗': 'Other chemotherapy', '无靶向': 'No targeted agent',
         '小分子靶向': 'Small-molecule targeted agent', '抗VEGF抗体': 'Anti-VEGF antibody', '未知': 'Unknown'}
# 数值编码的分类字段：研究编码 -> 含义
CODE_LEVEL = {
    'ECOG PS': {'0': '0', '1': '1'},
    '临床分期1，2，3，4': {'1': 'I', '2': 'II', '3': 'III', '4': 'IV'},
    '肿瘤数量': {'1': 'Single', '2': 'Multiple'},
    '肿瘤位置(最大病灶)': {'1': 'Left lobe', '2': 'Right lobe', '3': 'Both lobes', '4': 'Caudate lobe'},
    '动脉期强化': {'1': 'Diffuse hyperenhancement', '2': 'Rim enhancement', '3': 'Diffuse hypoenhancement'},
    '整体强化模式': {'1': 'Wash-in and wash-out', '2': 'Central delayed enhancement', '3': 'Persistent enhancement'},
    '早期RECIST 1.1-PR1': {'0': 'Non-PR', '1': 'PR'}}
YES_NO = {'0': 'No', '1': 'Yes'}


def median_months(t, e, reverse=False):
    kt, ks = kaplan_meier_estimator(e, t, reverse=reverse)
    return f'{kt[ks <= .5][0] / 30.4375:.1f}' if (ks <= .5).any() else 'Not reached'


def main():
    d = joblib.load(C.PRIVATE / 'dataset.joblib'); X, Y = d['X'], d['y']; n = len(X); rows = []
    add = lambda sec, var, val, miss=0: rows.append(dict(section=sec, variable=var, value=val, n_available=n - miss, n_missing=miss))
    add('Cohort', 'Patients', str(n))
    for ep in C.OUTCOMES:
        t, e = Y[ep]['time'], Y[ep]['event']
        add('Cohort', f'{ep} events, n (%)', f'{e.sum()} ({100 * e.sum() / n:.1f}%)')
        add('Cohort', f'Median {ep}, months (KM)', median_months(t, e))
        if ep == 'OS':
            add('Cohort', 'Median follow-up, months (reverse KM)', median_months(t, e, reverse=True))
    for f in C.FIELDS:
        v = X[f]; miss = int(v.isna().sum())
        sec = 'Post-treatment inputs' if f in C.POST else 'Baseline / treatment'
        if f in C.CONTINUOUS:
            v = pd.to_numeric(v)
            if f in C.LOG1P:
                v = np.expm1(v)
            elif f in C.POST[:3]:
                v = 100 * np.sign(v) * np.expm1(np.abs(v))
            md, lo, hi = v.quantile([.5, .25, .75])
            add(sec, f'{NAME[f]}, {UNIT[f]}, median (IQR)', f'{md:.1f} ({lo:.1f}–{hi:.1f})', miss)
        else:
            for lv, k in v.value_counts(dropna=False).sort_index().items():
                s = str(lv)
                lab = ('Missing' if pd.isna(lv) else CODE_LEVEL[f].get(s, s) if f in CODE_LEVEL
                       else YES_NO[s] if s in YES_NO else LEVEL.get(s, s))
                add(sec, f'{NAME[f]}: {lab}, n (%)', f'{k} ({100 * k / n:.1f}%)', miss)
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / 'T1_全队列特征与结局.csv', index=False, encoding='utf-8-sig')
    print('Table1 rows', len(df))


if __name__ == '__main__':
    main()
