"""步骤 1：从输入队列数据构建 160 例 × 43 字段分析数据集与 OS/PFS 结局。

只做确定性映射（不含任何依赖结局或折内拟合的处理），输出 PRIVATE/dataset.joblib
以及 output/tables/S00_43字段字典.csv。
"""
import hashlib
import re
import numpy as np
import pandas as pd
import joblib
from sksurv.util import Surv
import icc_config as C


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def map_target(v):
    """靶向/抗血管药物 -> 无靶向 / 抗VEGF抗体 / 小分子靶向。"""
    assert pd.notna(v), '靶向药物来源缺失'
    drugs = [s for s in str(v).split('+') if s and s != '无']
    if not drugs:
        return '无靶向'
    assert all(d in C.SMALL_TKI | {'贝伐珠单抗'} for d in drugs), f'未映射的靶向药物: {v}'
    return '抗VEGF抗体' if '贝伐珠单抗' in drugs else '小分子靶向'


def map_antibody(v):
    if pd.isna(v) or str(v).strip().upper() in {'NA', 'NAN', ''}:
        return np.nan
    s = str(v).strip()
    if s in {'1', '1.0', '阳性', '阳性(+)', '阳'}:
        return '阳性'
    if s in {'0', '0.0', '阴性', '阴性(-)', '阴'}:
        return '阴性'
    raise ValueError(f'未映射的乙肝抗体取值: {v}')


def as_category(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (float, int, np.number)) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


def build():
    if C.RAW_SHA256 is not None:
        assert sha256(C.RAW) == C.RAW_SHA256, 'Input spreadsheet SHA-256 mismatch'
    raw = pd.read_excel(C.RAW, sheet_name='数据')
    assert len(raw) == 160
    assert raw['病案号'].notna().all() and raw['病案号'].astype(str).is_unique
    assert len(C.FIELDS) == 43 and len(set(C.FIELDS)) == 43 and set(C.CONTINUOUS) <= set(C.FIELDS)

    X = pd.DataFrame(index=np.arange(len(raw)))
    rows = []
    for i, f in enumerate(C.FIELDS):
        s = raw[C.RAW_COLUMN.get(f, f)].copy()
        rule = '原值（分类，折内编码）'
        if f in C.CONTINUOUS:
            s = pd.to_numeric(s, errors='raise').astype(float)
            assert not np.isinf(s).any(), f
            rule = '原连续值'
        if f in C.LOG1P:
            assert (s.dropna() >= 0).all(), f
            s, rule = np.log1p(s), 'log1p'
        elif f in C.POST[:3]:
            s, rule = np.sign(s) * np.log1p(np.abs(s)), 'sign(x)·log1p(|x|)'
        elif f in ('Anti-HBeAg', 'Anti-HBcAg'):
            s, rule = s.map(map_antibody), '阳性/阴性，缺失保留'
        elif f == '用药_ICI类别':
            assert set(s.unique()) <= {'PD-1', 'PD-L1'}
            rule = 'PD-1 / PD-L1'
        elif f == '用药_化疗骨架':
            assert s.notna().all()
            s, rule = s.map(lambda v: C.CHEMO.get(v, '其他化疗')), 'GC/SOX/GEMOX/CAPOX/无化疗/其他化疗'
        elif f == '用药_靶向类别':
            s, rule = s.map(map_target), '无靶向/抗VEGF抗体/小分子靶向'
        elif f == '靶病灶肝外器官':
            s = s.map(lambda v: '未知' if pd.isna(v) else
                      '是' if re.search('肺|肾上腺|腹膜|骨|胸膜', str(v)) else '否')
            rule = '基线靶病灶含 肺/肾上腺/腹膜/骨/胸膜'
        elif f == '早期RECIST 1.1-PR1':
            v = pd.to_numeric(s, errors='raise')
            assert set(v.unique()) <= {0, 1}
            check = raw['复查1RECIST 1.1总评估（早期评估）'].astype(str).str.strip().eq('PR').astype(int)
            assert np.array_equal(check.to_numpy(), v.to_numpy()), '早期PR 与首次复查 RECIST 文字不一致'
            rule = '首次复查（约2周期）RECIST=PR 记 1'
        if f not in C.CONTINUOUS:
            s = s.map(as_category)
        X[f] = s
        group = ('疗后变化/早期PR' if f in C.POST else '临床及基线实验室' if i < 17
                 else '治疗类别' if i < 20 else 'CT肿瘤负荷/语义')
        rows.append(dict(order=i + 1, field=f, raw_column=C.RAW_COLUMN.get(f, f), group=group,
                         type='continuous' if f in C.CONTINUOUS else 'categorical', transform=rule,
                         missing_n=int(X[f].isna().sum()), levels=int(X[f].nunique(dropna=True))))

    y = {}
    for o in C.OUTCOMES:
        ev = pd.to_numeric(raw[f'{o} Event'], errors='raise').astype(bool).to_numpy()
        t = pd.to_numeric(raw[f'{o}-2'], errors='raise').to_numpy(float)
        y[o] = Surv.from_arrays(ev, t)
    assert y['OS']['event'].sum() == 73 and y['PFS']['event'].sum() == 86
    stage = pd.to_numeric(raw['临床分期1，2，3，4'], errors='raise').astype(int).to_numpy()

    C.PRIVATE.mkdir(parents=True, exist_ok=True)
    C.TABLES.mkdir(parents=True, exist_ok=True)
    dictionary = pd.DataFrame(rows)
    dictionary.to_csv(C.TABLES / 'S00_43字段字典.csv', index=False, encoding='utf-8-sig')
    data = dict(X=X, y=y, stage=stage, fields=C.FIELDS, raw_sha256=C.RAW_SHA256, dictionary=dictionary)
    joblib.dump(data, C.PRIVATE / 'dataset.joblib', compress=3)
    print('dataset', X.shape, 'OS events', int(y['OS']['event'].sum()), 'PFS events', int(y['PFS']['event'].sum()))
    return data


def load():
    d = joblib.load(C.PRIVATE / 'dataset.joblib')
    return d['X'].copy(), {o: v.copy() for o, v in d['y'].items()}


if __name__ == '__main__':
    build()
