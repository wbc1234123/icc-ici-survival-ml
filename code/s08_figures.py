"""步骤 8：全部主文与补充图生成（严格遵循 Discover Oncology 174 mm / 84 mm 规范，输出 600-dpi LZW TIFF + EPS + PDF + PNG）。

主文：
  - Fig1 研究设计（更新为 73 OS / 86 PFS 事件、2019.06–2025.09、外源 ALBI/39 基线对照、重拟合地标与双中心 LOCO，移除 DCA）
  - Fig2 47 工作流 C-index 基准
  - Fig3 47 工作流分时点 AUC 基准
  - Fig4 主模型验证（2×2 四联图：ROC + 校准曲线）
  - Fig5 SHAP 变量重要性汇总
  - Fig6 Top-4 变量 SHAP 依赖图
  - Fig7 III 期与 IV 期内部模型风险分组 KM 曲线
补充：
  - FigS1 四联图：(A, B) 全队列按 AJCC 第 8 版分期（II/III/IV 期）KM 曲线；(C, D) II 期内部模型风险描述性 KM 曲线
  - FigS2 四联图：(A, B) 固定预测地标敏感性；(C, D) 从头重拟合条件地标模型（43 变量 vs 39 纯基线，0/42/63/90 天）
  - FigS3 各预测时点病例/对照支持度与 tAUC（单栏 84 mm）
"""
import sys
import numpy as np
import pandas as pd
import joblib
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import icc_config as C
from icc_plot import *

MAIN = C.MAIN
HEAT = LinearSegmentedColormap.from_list('rdbu', ['#2166AC', '#92C5DE', '#F7F7F7', '#F4A582', '#B2182B'])
NOMINAL = {'肿瘤位置(最大病灶)', '用药_靶向类别', '用药_化疗骨架', '动脉期强化', '整体强化模式'}
NOMCOL = ['#7E6148', '#00A087', '#8491B4', '#F39B7F', '#4DBBD5', '#B09C85']


def short(lbl):
    return lbl.replace('Extra survival trees', 'ExtraTrees').replace('Elastic-net', 'Enet').replace('Survival-SVM', 'SurvSVM')


# ============================================================ Fig1 (174 mm × 82 mm)
def fig1():
    t6 = table('T6_最终模型').set_index('endpoint')
    summ = table('T2_全部工作流综合性能')
    n_complete = int(summ[summ.endpoint.eq('OS') & summ.complete & summ.candidate_auc_rank.notna()].shape[0])
    tun = joblib.load(C.PRIVATE / 'tasks' / 'OS_0_0.joblib')['tunings']
    fig = plt.figure(figsize=(174 * MM, 82 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 174), ylim=(0, 82)); ax.axis('off')
    head = ['#3C5488', '#4DBBD5', '#00A087', '#F39B7F', '#E64B35']
    cols = [
        ('Two-centre cohort', [
            '160 advanced ICC patients',
            '  Centre A: 92 · Centre B: 68',
            'Accrual: Jun 2019–Sep 2025',
            'OS: 73 deaths; PFS: 86 events',
            'PD-1 / PD-L1 combinations',
        ]),
        ('43 candidate predictors', [
            '39 pretreatment (day 0)',
            '  clinical · routine laboratory',
            '  19 CT semantic · regimen',
            '4 early dynamic (~2 cycles)',
            '  RECIST PR · ΔCA19-9',
            '  ΔCEA · ΔCRP',
        ]),
        ('Nested CV & benchmarks', [
            f'{n_complete} complete ML workflows',
            f'  ({len(tun):,} inner configs)',
            '  + nested inner-loop AUTO',
            '5 repeats × 5 outer × 3 inner',
            'Benchmarks: ALBI · top-k Cox',
            '  39-var baseline · AJCC stage',
        ]),
        ('Selected & AUTO models', [
            'OS: RFE-Cox + XGBoost(Cox)',
            f"  {int(t6.loc['OS', 'used_fields'])}/{int(t6.loc['OS', 'retained_fields'])} fields (+ AUTO)",
            'PFS: Extra survival trees',
            f"  {int(t6.loc['PFS', 'used_fields'])}/{int(t6.loc['PFS', 'retained_fields'])} fields (+ AUTO)",
            'De-identified JSON export',
        ]),
        ('Validation & sensitivity', [
            'Held-out OOF evaluation:',
            '  C-index · IPCW tAUC · Brier',
            '  calibration (12, 18, 24 mo)',
            'Within-stage III/IV separation',
            'Refitted landmarks (42/63/90d)',
            'Leave-one-centre-out (A↔B)',
        ]),
    ]
    w, gap, x0 = 32.0, 2.4, 2.2
    for i, (title, body) in enumerate(cols):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 8), w, 60, boxstyle='round,pad=0,rounding_size=2', fc='#F7F9FB', ec=head[i], lw=.9))
        ax.add_patch(FancyBboxPatch((x, 60), w, 8.2, boxstyle='round,pad=0,rounding_size=2', fc=head[i], ec=head[i], lw=.9))
        ax.text(x + w / 2, 64.1, title, ha='center', va='center', color='white', weight='bold', fontsize=6.4)
        for k, line in enumerate(body):
            ind = line.startswith('  ')
            ax.text(x + 1.3 + (1.3 if ind else 0), 54.2 - k * 7.2, ('' if ind else '• ') + line.strip(),
                    fontsize=5.2 if ind else 5.4, color='#444444' if ind else '#1B2A38', va='center')
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + w + .3, 38), (x + w + gap - .3, 38), arrowstyle='-|>', mutation_scale=8,
                                         color='#555555', lw=.8))
    ax.text(2.8, 75.5, 'Study workflow and validation architecture', fontsize=8.5, weight='bold')
    ax.text(2.8, 3.0, 'All preprocessing, feature selection, tuning and recalibration were performed strictly inside training folds; full-cohort refits were used for model export and descriptive SHAP analysis.',
            fontsize=6.0, color='#555555')
    save(fig, 'Fig1_Study_design')


# ============================================================ Fig2 / Fig3 (174 mm × 184 mm)
def benchmark(kind):
    summ, det = table('T2_全部工作流综合性能'), table('T3_全部工作流分时点性能')
    fig = plt.figure(figsize=(174 * MM, 184 * MM)); heat = []
    for k, ep in enumerate(C.OUTCOMES):
        d = summ[(summ.endpoint == ep) & summ.complete & summ.candidate_auc_rank.notna() & (summ.workflow != 'UniCox_StepBackward')].copy()
        assert len(d) == 47
        if kind == 'C':
            d = d.sort_values('cindex', ascending=False, kind='stable').reset_index(drop=True)
            vals = d[['cindex', 'uno_c']].to_numpy(); heads = ['C', 'Uno\nC']
            m, lo, hi = d.cindex, d.cindex_low, d.cindex_high; vmin, vmax = .50, .75
            xlab = 'Harrell C-index (95% CI)'
        else:
            d = d.sort_values('mean_auc', ascending=False, kind='stable').reset_index(drop=True)
            vals = np.array([[det[(det.endpoint == ep) & (det.workflow == w) & (det.months == mo)].auc.iloc[0]
                              for mo in MONTHS] for w in d.workflow])
            heads = ['12\nmo', '18\nmo', '24\nmo']
            m, lo, hi = d.mean_auc, d.mean_auc_low, d.mean_auc_high; vmin, vmax = .50, .85
            xlab = 'Mean time-dependent AUC (95% CI)'
        n = len(d); x0 = .18 + k * .50
        ah = fig.add_axes([x0, .085, .032 * vals.shape[1], .85])
        ab = fig.add_axes([x0 + .032 * vals.shape[1] + .012, .085, .180, .85])
        ah.imshow(vals, aspect='auto', cmap=HEAT, vmin=vmin, vmax=vmax)
        for i in range(n):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                ah.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=5.2,
                        color='white' if (v > vmin + .85 * (vmax - vmin) or v < vmin + .12 * (vmax - vmin)) else 'black')
        sel = int(np.where(d.workflow == MAIN[ep])[0][0])
        ah.set_yticks(range(n)); ah.set_yticklabels([short(l) for l in d.label], fontsize=5.8)
        ah.set_xticks(range(vals.shape[1])); ah.set_xticklabels(heads, fontsize=6.0)
        ah.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=1.5)
        for s in ah.spines.values():
            s.set_visible(False)
        ah.get_yticklabels()[sel].set_color(SEL); ah.get_yticklabels()[sel].set_fontweight('bold')
        ah.add_patch(plt.Rectangle((-.5, sel - .5), vals.shape[1], 1, fill=False, ec=SEL, lw=1.0))
        colors = [SEL if i == sel else '#7F7F7F' for i in range(n)]
        ab.hlines(range(n), lo, hi, color=colors, lw=.65)
        ab.scatter(m, range(n), s=[11 if i == sel else 5.5 for i in range(n)], c=colors, zorder=3, lw=0)
        ab.axvline(.5, color='#BBBBBB', lw=.55, ls='--')
        ab.set_ylim(n - .5, -.5); ab.set_yticks([]); ab.spines['left'].set_visible(False)
        ab.set_xlim(.40, .96 if kind == 'AUC' else .86); ab.set_xlabel(xlab, fontsize=6.5)
        ab.set_title(ep, loc='left', fontsize=8.0, weight='bold', color=ECOL[ep], pad=12)
        ab.text(hi[sel] + .01, sel, f'{m[sel]:.3f}', fontsize=6.0, color=SEL, weight='bold', va='center')
        heat.append(ah)
    cax = fig.add_axes([.40, .008, .2, .008])
    fig.colorbar(ScalarMappable(Normalize(vmin, vmax), HEAT), cax=cax, orientation='horizontal')
    cax.tick_params(labelsize=6.0, length=1.5); cax.set_title('C-index' if kind == 'C' else 'AUC', fontsize=6.2, pad=2)
    panel_labels(fig, [heat])
    save(fig, 'Fig2_Cindex_benchmark' if kind == 'C' else 'Fig3_AUC_benchmark')


# ============================================================ Fig4 (174 mm × 146 mm, 2×2 clean ROC + Calibration without DCA)
def validation():
    met = joblib.load(C.PRIVATE / 'metrics.joblib')
    det, cal = met['details'], met['calibration']
    fig, axs = plt.subplots(2, 2, figsize=(174 * MM, 146 * MM),
                            gridspec_kw={'wspace': .30, 'hspace': .36, 'left': .09, 'right': .98, 'top': .95, 'bottom': .08})
    for r, ep in enumerate(C.OUTCOMES):
        dd = det[(det.endpoint == ep) & (det.workflow == MAIN[ep])].set_index('months')
        ax = axs[r, 0]; ax.plot([0, 1], [0, 1], ls='--', c='#BBBBBB', lw=.65); hs = []
        for day, mo in zip(TIMES, MONTHS):
            x, y = met['roc'][(ep, MAIN[ep], float(day))]; q = dd.loc[mo]
            assert abs(np.trapezoid(y, x) - q.auc) < 1e-10
            ax.plot(x, y, c=TCOL[mo], lw=1.25)
            hs.append(Line2D([], [], c=TCOL[mo], lw=1.3, label=f'{mo} mo: {q.auc:.3f} ({q.auc_low:.3f}–{q.auc_high:.3f})'))
        ax.legend(handles=hs, loc='lower right', fontsize=6.1, title='IPCW AUC (95% CI)', title_fontsize=6.3,
                  handlelength=1.4, borderaxespad=.3)
        ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.01), xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1],
               xlabel='1 − Specificity', ylabel='Sensitivity')
        ax.set_title(f'{ep} · Time-dependent ROC', loc='left', fontsize=7.6, weight='bold', color=ECOL[ep])

        ax = axs[r, 1]; ax.plot([0, 1], [0, 1], c='#BBBBBB', ls='--', lw=.65); hs = []
        for mo in MONTHS:
            d = cal[(cal.endpoint == ep) & (cal.workflow == MAIN[ep]) & (cal.months == mo)]
            z = d.groupby('group')[['predicted', 'observed']].agg(['mean', 'std'])
            ax.errorbar(z['predicted']['mean'], z['observed']['mean'], yerr=z['observed']['std'], fmt='o-',
                        c=TCOL[mo], ms=3.6, lw=1.15, capsize=2.0, elinewidth=.7)
            q = dd.loc[mo]
            hs.append(Line2D([], [], c=TCOL[mo], marker='o', ms=3.5, lw=1.1,
                             label=f'{mo} mo: Brier {q.brier:.3f}, slope {q.calibration_slope:.2f}'))
        ax.legend(handles=hs, loc='lower right', fontsize=6.1, handlelength=1.4, borderaxespad=.3)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1],
               xlabel='Predicted event probability', ylabel='Observed event proportion (IPCW)')
        ax.set_title(f'{ep} · Grouped calibration', loc='left', fontsize=7.6, weight='bold', color=ECOL[ep])
    for ax in axs.ravel():
        ax.set_box_aspect(1)
    panel_labels(fig, axs.tolist())
    save(fig, 'Fig4_Validation_ROC_Calibration')


# ============================================================ FigS3 (Single-column 84 mm × 64 mm)
def tauc_support():
    det, sup = table('T3_全部工作流分时点性能'), table('S02_各时点事件与对照支持')
    fig, ax = plt.subplots(figsize=(84 * MM, 64 * MM))
    for k, ep in enumerate(C.OUTCOMES):
        dd = det[(det.endpoint == ep) & (det.workflow == MAIN[ep])].sort_values('months')
        xs = np.array(MONTHS) + (-.5 if ep == 'OS' else .5)
        ax.errorbar(xs, dd.auc, yerr=[dd.auc - dd.auc_low, dd.auc_high - dd.auc], fmt='o-', c=ECOL[ep], ms=3.8, lw=1.1,
                    capsize=2.2, elinewidth=.75, label=ep)
        for xx, mo in zip(xs, MONTHS):
            s = sup[(sup.endpoint == ep) & (sup.months == mo)].iloc[0]
            ax.text(xx, .405 + .048 * k, f'{int(s.events)}/{int(s.controls)}', ha='center', fontsize=6.0, color=ECOL[ep])
    ax.text(18, .51, 'events / controls', ha='center', fontsize=6.0, color='#555555')
    ax.axhline(.5, c='#BBBBBB', ls='--', lw=.6)
    ax.set(xticks=MONTHS, xlim=(9, 27), ylim=(.38, 1.0), xlabel='Prediction horizon (months)', ylabel='Time-dependent AUC')
    ax.legend(loc='upper left', ncol=2, fontsize=6.2)
    save(fig, 'FigS3_tAUC_by_horizon', 'supplement')


# ============================================================ FigS2 (174 mm × 116 mm, 2×2 Fixed + True Refitted 43v vs 39v)
def landmark():
    df_fix = table('S14_landmark敏感性')
    df_ref = table('R1_S6B_重拟合条件地标_43vs39')
    marks = sorted(df_fix.landmark_days.unique())
    fig, axs = plt.subplots(2, 2, figsize=(174 * MM, 116 * MM),
                            gridspec_kw={'wspace': .28, 'hspace': .42, 'left': .08, 'right': .98, 'top': .94, 'bottom': .09})
    # Top row (A, B): Fixed out-of-fold predictions
    for k, (m, lab) in enumerate([('cindex', 'Harrell C-index'), ('mean_auc', 'Mean time-dependent AUC')]):
        ax = axs[0, k]
        for ep, dx in [('OS', -2.2), ('PFS', 2.2)]:
            d = df_fix[df_fix.endpoint == ep]
            ax.errorbar(d.landmark_days + dx, d[m], yerr=[d[m] - d[m + '_low'], d[m + '_high'] - d[m]],
                        fmt='o-', c=ECOL[ep], ms=3.5, lw=1.05, capsize=2, elinewidth=.7, label=f'{ep} (fixed OOF)')
        ax.axhline(.5, c='#BBBBBB', ls='--', lw=.6)
        ax.set(xticks=marks, xlabel='Landmark (days after treatment start)', ylabel=lab, ylim=(.48, .92))
        ax.set_xticklabels(['0\n(day 0)'] + [str(int(v)) for v in marks[1:]])
        ax.set_title(f'Fixed predictions · {lab}', loc='left', fontsize=7.2, weight='bold')
        if k == 0:
            ax.legend(loc='lower left', fontsize=6.0)

    # Bottom row (C, D): True refitted conditional landmark models (43-var vs 39-var Pretreatment-only)
    for k, ep in enumerate(['OS', 'PFS']):
        ax = axs[1, k]
        for mset, lbl, ls_style, mk_style, dx, col in [
            ('43_Baseline_plus_Dynamic', '43 vars (baseline + early dynamic)', '-', 'o', -2.2, ECOL[ep]),
            ('39_Pretreatment_only', '39 vars (pretreatment-only)', '--', 's', 2.2, '#555555'),
        ]:
            d = df_ref[(df_ref.endpoint == ep) & (df_ref.model_set == mset)].sort_values('landmark_days')
            ax.errorbar(d.landmark_days + dx, d.cindex,
                        yerr=[d.cindex - d.cindex_low, d.cindex_high - d.cindex],
                        fmt=mk_style + ls_style, c=col, ms=3.5, lw=1.05, capsize=2, elinewidth=.7, label=lbl)
        ax.axhline(.5, c='#BBBBBB', ls='--', lw=.6)
        ax.set(xticks=marks, xlabel='Refitted landmark (days after treatment start)', ylabel='Refitted C-index (95% CI)', ylim=(.48, .85))
        ax.set_xticklabels(['0\n(day 0)'] + [str(int(v)) for v in marks[1:]])
        ax.set_title(f'{ep} · Refitted conditional landmarks (43 vs 39 vars)', loc='left', fontsize=7.2, weight='bold', color=ECOL[ep])
        ax.legend(loc='lower left', fontsize=6.0)

    panel_labels(fig, axs.tolist())
    save(fig, 'FigS2_Landmark_sensitivity', 'supplement')


# ============================================================ Fig5 / Fig6 SHAP (174 mm wide)
SHAPCM = LinearSegmentedColormap.from_list('shap', ['#008AFB', '#7B3FBF', '#FF0052'])
SHORTMODEL = {'OS': 'RFE-Cox+XGB(Cox)', 'PFS': 'ExtraTrees'}
SHORTCAT = {'Small molecule': 'Small-\nmolecule', 'Anti-VEGF': 'Anti-\nVEGF', 'Left lobe': 'Left', 'Right lobe': 'Right',
            'Both lobes': 'Both', 'Caudate lobe': 'Caud.'}


def shap_load(ep):
    s = joblib.load(C.PRIVATE / f'shap_{ep}.joblib')
    t = table(f'S12_SHAP_{ep}_43字段').dropna(subset=['rank_mean_three_times'])
    t = t.sort_values('rank_mean_three_times').reset_index(drop=True)
    assert np.abs(s['base'][None] + s['phi'].sum(1) - s['target']).max() < 1e-8
    return s, t


def feature_color(s, f):
    v = s['display'][f]
    if f in C.CONTINUOUS:
        x = pd.to_numeric(v).to_numpy(float)
        if f in C.LOG1P:
            x = np.log1p(np.clip(x, 0, None))
        return np.where(np.isnan(x), np.nan, pd.Series(x).rank(pct=True).to_numpy())
    cats = sorted([c for c in v.unique() if c != 'Missing'], key=lambda c: (c not in ('No', 'None', 'Non-PR', 'Male'), str(c)))
    code = v.map({c: i for i, c in enumerate(cats)}).to_numpy(float)
    return code / max(len(cats) - 1, 1)


def swarm(x, width=.38, nb=55):
    x = np.asarray(x); off = np.zeros_like(x)
    edges = np.linspace(x.min(), x.max() + 1e-12, nb + 1)
    b = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)
    cnt = np.bincount(b, minlength=nb); mx = max(cnt.max(), 1)
    for k in range(nb):
        idx = np.where(b == k)[0]
        if not len(idx):
            continue
        idx = idx[np.argsort(x[idx])]; sp = width * len(idx) / mx
        o = np.linspace(-sp, sp, len(idx)) if len(idx) > 1 else np.zeros(1)
        off[idx] = np.random.default_rng(k).permutation(o)
    return off


def fig5():
    fig = plt.figure(figsize=(174 * MM, 142 * MM))
    outer = fig.add_gridspec(2, 1, hspace=.43, left=.18, right=.95, bottom=.11, top=.95); grid = []
    for r, ep in enumerate(C.OUTCOMES):
        s, t = shap_load(ep); top = t.head(10)
        gs = outer[r].subgridspec(1, 5, width_ratios=[1.05, 1, 1, 1, .05], wspace=.2)
        ab = fig.add_subplot(gs[0]); yy = np.arange(10)
        for k, mo in enumerate(MONTHS):
            ab.barh(yy + (k - 1) * .26, top[f'mean_abs_SHAP_{mo}m_pp'], height=.26, color=TCOL[mo], label=f'{mo} mo', lw=0)
        ab.set_yticks(yy); ab.set_yticklabels(list(top.variable), fontsize=6.2)
        ab.set_ylim(9.6, -.6); ab.set_xlabel('mean |SHAP| (pp)'); ab.legend(loc='lower right', fontsize=6.0, handlelength=1)
        ab.set_title(f'{ep} · {SHORTMODEL[ep]}', fontsize=7.2, loc='left', weight='bold', color=ECOL[ep])
        first = None
        allph = np.concatenate([s['phi'][:, C.FIELDS.index(f), :].ravel() * 100 for f in top.source_field])
        pad = .04 * (allph.max() - allph.min()); xr = (allph.min() - pad, allph.max() + pad)
        for k, mo in enumerate(MONTHS):
            ax = fig.add_subplot(gs[k + 1], sharey=ab); first = first or ax
            ax.axvline(0, c='#999999', lw=.5)
            for i, f in enumerate(top.source_field):
                ph = s['phi'][:, C.FIELDS.index(f), k] * 100
                off = swarm(ph)
                if f in NOMINAL:
                    v = s['display'][f].to_numpy()
                    for q, col in zip(sorted(set(v) - {'Missing'}), NOMCOL):
                        mk = v == q; ax.scatter(ph[mk], i + off[mk], s=2.4, c=col, lw=0, rasterized=True)
                    continue
                c = feature_color(s, f); na = np.isnan(c)
                ax.scatter(ph[na], i + off[na], s=2.4, c='#BBBBBB', lw=0)
                ax.scatter(ph[~na], i + off[~na], s=2.4, c=c[~na], cmap=SHAPCM, vmin=0, vmax=1, lw=0, rasterized=True)
            ax.set_xlim(*xr)
            ax.tick_params(axis='y', left=False, labelleft=False); ax.set_xlabel('SHAP value (pp)')
            ax.set_title(f'{mo} months', fontsize=7.2, color=TCOL[mo], weight='bold')
        ab.set_yticklabels([v + (' †' if f in NOMINAL else '') for v, f in zip(top.variable, top.source_field)], fontsize=6.2)
        for lab, tm in zip(ab.get_yticklabels(), top.timing):
            if tm != 'baseline':
                lab.set_style('italic'); lab.set_color('#8B0000')
        cb = fig.colorbar(ScalarMappable(cmap=SHAPCM), cax=fig.add_subplot(gs[4]), ticks=[0, 1])
        cb.ax.set_yticklabels(['Low', 'High'], fontsize=6.0); cb.set_label('Feature value', fontsize=6.2, labelpad=-4)
        cb.outline.set_linewidth(.4)
        nom = [(f, v) for f, v in zip(top.source_field, top.variable) if f in NOMINAL]
        if nom:
            hd, lb = [], []
            for f, name in nom:
                hd.append(Line2D([], [], ls='')); lb.append(f'† {name}:')
                for q, col in zip(sorted(set(s['display'][f]) - {'Missing'}), NOMCOL):
                    hd.append(Line2D([], [], ls='', marker='o', ms=3, mfc=col, mec='none')); lb.append(str(q))
            fig.legend(hd, lb, loc='upper center', ncol=len(hd), fontsize=5.8, frameon=False, handletextpad=.1,
                       columnspacing=.8, bbox_to_anchor=(.6, outer[r].get_position(fig).y0 - .045))
        grid.append([ab, first])
    panel_labels(fig, grid)
    save(fig, 'Fig5_SHAP_summary')


def smooth(x, y, g, bw):
    w = np.exp(-.5 * ((g[:, None] - x[None]) / bw) ** 2)
    return (w * y).sum(1) / w.sum(1)


def fig6():
    fig, axs = plt.subplots(2, 4, figsize=(174 * MM, 94 * MM), gridspec_kw={'wspace': .40, 'hspace': .64})
    ca = 'CA199_变化率'
    for r, ep in enumerate(C.OUTCOMES):
        s, t = shap_load(ep)
        for c, (_, z) in enumerate(t.head(4).iterrows()):
            ax = axs[r, c]; f = z.source_field; j = C.FIELDS.index(f); v = s['display'][f]
            ax.axhline(0, c='#999999', lw=.5)
            if f in C.CONTINUOUS:
                x = pd.to_numeric(v).to_numpy(float); ok = ~np.isnan(x); lg = f in C.LOG1P
                fwd = (lambda a: np.sign(a) * np.log1p(np.abs(a) / 100)) if f == ca else (np.log if lg else (lambda a: a))
                inv = (lambda b: np.sign(b) * np.expm1(np.abs(b)) * 100) if f == ca else (np.exp if lg else (lambda b: b))
                xt = fwd(np.clip(x[ok], 1e-3, None) if lg else x[ok])
                g = np.linspace(np.quantile(xt, .03), np.quantile(xt, .97), 80)
                bw = (np.quantile(xt, .75) - np.quantile(xt, .25)) * .45 + 1e-9
                for k, mo in enumerate(MONTHS):
                    ph = s['phi'][:, j, k] * 100
                    ax.scatter(x[ok], ph[ok], s=3, color=TCOL[mo], alpha=.45, lw=0, rasterized=True)
                    ax.plot(inv(g), smooth(xt, ph[ok], g, bw), c=TCOL[mo], lw=1.2)
                if f == ca:
                    ax.set_xscale('symlog', linthresh=100); ax.set_xticks([-100, 0, 100, 1000])
                    ax.set_xticklabels(['−100', '0', '100', '1000'])
                elif lg:
                    ax.set_xscale('log')
                ax.set_xlabel(f'{z.variable} ({z.unit})', fontsize=6.2)
            else:
                cats = sorted(v.unique(), key=lambda q: (q not in ('No', 'None', 'Non-PR'), str(q)))
                for k, mo in enumerate(MONTHS):
                    ph = s['phi'][:, j, k] * 100
                    for ci_idx, cat in enumerate(cats):
                        bp = ax.boxplot(ph[(v == cat).to_numpy()], positions=[ci_idx + (k - 1) * .25], widths=.2, showfliers=False,
                                        patch_artist=True, medianprops=dict(color='black', lw=.7), whiskerprops=dict(lw=.5),
                                        capprops=dict(lw=.5), boxprops=dict(lw=.4))
                        bp['boxes'][0].set_facecolor(TCOL[mo]); bp['boxes'][0].set_alpha(.8)
                ns = [int((v == q).sum()) for q in cats]
                ax.set_xticks(range(len(cats)))
                ax.set_xticklabels([f'{SHORTCAT.get(q, q)}\nn={n}' for q, n in zip(cats, ns)], fontsize=5.8 if len(cats) < 4 else 5.2)
                ax.set_xlabel(z.variable, fontsize=6.2)
            ax.set_ylabel('SHAP (pp)' if c == 0 else '')
            ax.set_title(f'{ep} · #{int(z.rank_mean_three_times)}', loc='left', fontsize=6.8, color=ECOL[ep], weight='bold')
    fig.legend(handles=[Line2D([], [], c=TCOL[m], marker='o', ms=3, lw=1, label=f'{m} months') for m in MONTHS],
               loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.0), fontsize=6.4)
    panel_labels(fig, axs.tolist())
    save(fig, 'Fig6_SHAP_dependence')


# ============================================================ Fig7 & FigS1 (174 mm wide)
ROMAN = {2: 'II', 3: 'III', 4: 'IV'}
TICKS = [0, 6, 12, 18, 24]
KM_ROWS = []


def km_panel(fig, spec, ep, stage, ws, t05, t08, t03, t00):
    d = ws[(ep, 'Main_selected')]
    e, t = d['y']['event'].astype(bool), d['y']['time'].astype(float); hi = d['high_group'].astype(bool)
    m = d['stage'] == stage; e, t, g = e[m], t[m], hi[m]; sn = ROMAN[stage]
    sub = spec.subgridspec(2, 1, height_ratios=[3.3, 1], hspace=.14)
    ax = fig.add_subplot(sub[0]); at = fig.add_subplot(sub[1], sharex=ax)
    for grp, key in [(False, 'Low'), (True, 'High')]:
        sel = g == grp; xs, ss, lo, hh = km(t[sel], e[sel])
        px, ps, pl, ph = [np.append(a, b) for a, b in zip((xs, ss, lo, hh), (max(t[sel].max(), xs[-1]), ss[-1], lo[-1], hh[-1]))]
        ax.step(px / DPM, ps, where='post', c=RISK[key], lw=1.2)
        ax.fill_between(px / DPM, pl, ph, step='post', color=RISK[key], alpha=.10, lw=0)
        cen = t[sel][~e[sel]]
        ax.plot(cen / DPM, ss[np.searchsorted(xs, cen, side='right') - 1], '|', c=RISK[key], ms=3.5, mew=.6)
        ref = t05[(t05.endpoint == ep) & (t05.variant == 'Main_selected') & (t05.stage == sn) &
                  (t05.risk_group == ('Higher' if grp else 'Lower'))].iloc[0]
        assert sel.sum() == ref.n and e[sel].sum() == ref.events
        for mo, day in zip(MONTHS, TIMES):
            assert abs(ss[np.searchsorted(xs, day, side='right') - 1] - ref[f'S_{mo}m']) < 1e-9
        nr = []
        for tk in TICKS:
            n_at = int((t[sel] >= tk * DPM).sum()) if tk else int(sel.sum()); nr.append(n_at)
            r8 = t08[(t08.endpoint == ep) & (t08.stage == sn) & (t08.variant == 'Main_selected') &
                     (t08.risk_group == ('Higher' if grp else 'Lower')) & (t08.month == tk)]
            if len(r8):
                assert n_at == r8.n_at_risk.iloc[0]
            at.text(tk, 0 if grp else 1, str(n_at), ha='center', va='center', fontsize=6.0, color=RISK[key])
        KM_ROWS.append({'endpoint': ep, 'stage': sn, 'risk_group': key, 'n': int(sel.sum()), 'events': int(e[sel].sum()),
                        **{f'at_risk_{tk}m': v for tk, v in zip(TICKS, nr)}})
    x2, p = logrank(t, e, g)
    hr = t03[(t03.endpoint == ep) & (t03.variant == 'Main_selected') & (t03.scope == sn)]
    a12 = t00[(t00['终点'] == ep) & (t00['原始分期'] == sn)]
    txt = fmt_p(p).replace('P', 'Log-rank P')
    if len(a12):
        txt += f"\n12-mo AUC {a12['12月AUC'].iloc[0]:.3f}"
    if len(hr):
        txt += f"\nHR per IQR {hr.HR.iloc[0]:.2f} ({hr.HR_low.iloc[0]:.2f}–{hr.HR_high.iloc[0]:.2f})"
    ax.text(.97, .98, txt, transform=ax.transAxes, ha='right', va='top', fontsize=5.8, linespacing=1.25,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.88, edgecolor='none'))
    KM_ROWS[-1].update(logrank_chi2=x2, logrank_P=p); KM_ROWS[-2].update(logrank_chi2=x2, logrank_P=p)
    ax.set(ylim=(0, 1.07), xlim=(0, 25), ylabel=f'{"Overall" if ep == "OS" else "Progression-free"} survival')
    ax.set_title(f'{ep} · Stage {sn} (n={m.sum()})', loc='left', fontsize=7.2, weight='bold', color=ECOL[ep])
    ax.tick_params(labelbottom=False)
    ax.legend([Line2D([], [], c=RISK['Low']), Line2D([], [], c=RISK['High'])],
              [f'Lower risk (n={(~g).sum()})', f'Higher risk (n={g.sum()})'], fontsize=5.9,
              loc='lower left', framealpha=.9, facecolor='white', edgecolor='none')
    at.set(ylim=(-.6, 1.6), yticks=[0, 1], xticks=TICKS, xlabel='Months since treatment start')
    at.set_yticklabels(['Higher', 'Lower'], fontsize=6.0)
    for lab, key in zip(at.get_yticklabels(), ['High', 'Low']):
        lab.set_color(RISK[key])
    at.spines['left'].set_visible(False); at.tick_params(axis='y', length=0, pad=9)
    at.text(-.02, 1.08, 'Number at risk', transform=at.transAxes, fontsize=6.0, ha='right', va='bottom', style='italic')
    return ax


def whole_cohort_stage_panel(fig, spec, ep, dset, st_tab):
    """全队列按 AJCC 8th 临床分期（II / III / IV）直接绘制 KM 曲线与在险人数。"""
    y = dset['y'][ep]; stage = dset['stage']
    e, t = y['event'].astype(bool), y['time'].astype(float)
    sub = spec.subgridspec(2, 1, height_ratios=[3.0, 1.15], hspace=.15)
    ax = fig.add_subplot(sub[0]); at = fig.add_subplot(sub[1], sharex=ax)
    handles, labels_l = [], []
    for row_y, (s_num, sn) in enumerate([(4, 'IV'), (3, 'III'), (2, 'II')]):
        sel = stage == s_num
        xs, ss, lo, hh = km(t[sel], e[sel])
        px, ps = np.append(xs, max(t[sel].max(), xs[-1])), np.append(ss, ss[-1])
        ax.step(px / DPM, ps, where='post', c=SCOL[sn], lw=1.25)
        cen = t[sel][~e[sel]]
        ax.plot(cen / DPM, ss[np.searchsorted(xs, cen, side='right') - 1], '|', c=SCOL[sn], ms=3.5, mew=.6)
        r_st = st_tab[(st_tab.endpoint == ep) & (st_tab.stage == sn)].iloc[0]
        handles.append(Line2D([], [], c=SCOL[sn], lw=1.3))
        labels_l.append(f"Stage {sn} (n={int(sel.sum())}, med {r_st.median_months:.1f} mo)")
        for tk in TICKS:
            n_at = int((t[sel] >= tk * DPM).sum()) if tk else int(sel.sum())
            at.text(tk, row_y, str(n_at), ha='center', va='center', fontsize=5.9, color=SCOL[sn])
    p_glob = st_tab[st_tab.endpoint == ep].global_logrank_p.iloc[0]
    ax.text(.97, .96, f"Global log-rank {fmt_p(p_glob)}", transform=ax.transAxes, ha='right', va='top', fontsize=6.1)
    ax.set(ylim=(0, 1.03), xlim=(0, 25), ylabel=f'{"Overall" if ep == "OS" else "Progression-free"} survival')
    ax.set_title(f'{ep} · Whole cohort by AJCC stage (n=160)', loc='left', fontsize=7.2, weight='bold', color=ECOL[ep])
    ax.tick_params(labelbottom=False)
    ax.legend(handles[::-1], labels_l[::-1], loc='lower left', fontsize=5.8)
    at.set(ylim=(-.6, 2.6), yticks=[0, 1, 2], xticks=TICKS, xlabel='Months since treatment start')
    at.set_yticklabels(['Stage IV', 'Stage III', 'Stage II'], fontsize=5.8)
    for lab, sn in zip(at.get_yticklabels(), ['IV', 'III', 'II']):
        lab.set_color(SCOL[sn])
    at.spines['left'].set_visible(False); at.tick_params(axis='y', length=0, pad=10)
    at.text(-.02, 1.06, 'Number at risk', transform=at.transAxes, fontsize=5.9, ha='right', va='bottom', style='italic')
    return ax


def stage_km():
    ws = joblib.load(C.PRIVATE / 'within_stage.joblib')['patient_data']
    dset = joblib.load(C.PRIVATE / 'dataset.joblib')
    st_tab = table('R1_Stage_WholeCohort_KM')
    args = [table(n, 'stage') for n in ('Table05_同分期高低风险生存描述', 'Table08_KM在险人数',
                                         'Table03_连续风险与分期内关联', 'Table00_同分期核心结果')]
    fig = plt.figure(figsize=(174 * MM, 150 * MM))
    gs = fig.add_gridspec(2, 2, wspace=.28, hspace=.38, left=.085, right=.98, bottom=.06, top=.97)
    a = [km_panel(fig, gs[i // 2, i % 2], ep, st, ws, *args) for i, (ep, st) in enumerate([('OS', 3), ('OS', 4), ('PFS', 3), ('PFS', 4)])]
    panel_labels(fig, [a[:2], a[2:]]); save(fig, 'Fig7_Within_stage_KM')

    # FigS1: (A, B) Whole cohort by AJCC 8th stage (II/III/IV); (C, D) Descriptive Stage II by model risk group
    fig = plt.figure(figsize=(174 * MM, 152 * MM))
    gs = fig.add_gridspec(2, 2, wspace=.28, hspace=.40, left=.095, right=.98, bottom=.06, top=.97)
    top_row = [whole_cohort_stage_panel(fig, gs[0, i], ep, dset, st_tab) for i, ep in enumerate(C.OUTCOMES)]
    bot_row = [km_panel(fig, gs[1, i], ep, 2, ws, *args) for i, ep in enumerate(C.OUTCOMES)]
    panel_labels(fig, [top_row, bot_row]); save(fig, 'FigS1_Stage_KM', 'supplement')
    pd.DataFrame(KM_ROWS).to_csv(C.TABLES / 'S15_同分期KM_在险人数与logrank.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    which = sys.argv[1:] or ['fig1', 'bench', 'val', 'shap', 'km', 'supp']
    if 'fig1' in which: fig1()
    if 'bench' in which: benchmark('C'); benchmark('AUC')
    if 'val' in which: validation()
    if 'shap' in which: fig5(); fig6()
    if 'km' in which: stage_km()
    if 'supp' in which: landmark(); tauc_support()
    print('all Discover Oncology figures generated:', which)
