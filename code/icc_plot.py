"""作图公共设置：Springer Nature / Discover Oncology 规范（Arial ≥6 pt、双栏宽 174 mm / 单栏宽 84 mm、600 dpi LZW-TIFF + EPS + PDF + PNG）。"""
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import chi2
import icc_config as C

MM = 1 / 25.4
DPM = 30.4375                      # 每月天数
MONTHS = [12, 18, 24]
TIMES = [365, 548, 730]
MODEL_LABEL = {'OS': 'RFE-Cox + XGBoost-Cox', 'PFS': 'Extra survival trees'}
TCOL = {12: '#3C5488', 18: '#00A087', 24: '#E64B35'}
ECOL = {'OS': '#3C5488', 'PFS': '#B2182B'}
SCOL = {'II': '#00A087', 'III': '#3C5488', 'IV': '#E64B35'}
RISK = {'Low': '#00468B', 'High': '#ED0000'}
SEL = '#E64B35'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 7.0, 'axes.titlesize': 7.5, 'axes.labelsize': 7.0, 'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5, 'legend.fontsize': 6.2, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'axes.unicode_minus': False, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'lines.linewidth': 1.1, 'legend.frameon': False, 'text.color': 'black',
    'axes.labelcolor': 'black', 'savefig.facecolor': 'white'
})


def table(name, sub=''):
    return pd.read_csv((C.TABLES / sub / f'{name}.csv') if sub else C.TABLES / f'{name}.csv', encoding='utf-8-sig')


def save(fig, stem, sub='main'):
    d = C.FIGS / sub; d.mkdir(parents=True, exist_ok=True)
    target_w_in = float(fig.get_size_inches()[0])
    target_w_px = int(round(target_w_in * 600))
    for ext in ('pdf', 'svg', 'eps'):
        fig.savefig(d / f'{stem}.{ext}', bbox_inches='tight', pad_inches=0.03, facecolor='white')
    png_p = d / f'{stem}.png'
    fig.savefig(png_p, dpi=600, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    # Enforce exact Springer Nature column width (84.0 mm = 1984 px or 174.0 mm = 4110 px at 600 dpi)
    with Image.open(png_p) as im:
        rgb = im.convert('RGB')
        if rgb.width != target_w_px:
            new_h = int(round(rgb.height * (target_w_px / rgb.width)))
            rgb = rgb.resize((target_w_px, new_h), Image.Resampling.LANCZOS)
        rgb.save(png_p, format='PNG', dpi=(600, 600))
        rgb.save(d / f'{stem}.tiff', format='TIFF', compression='tiff_lzw', dpi=(600, 600))
    plt.close(fig)


def panel_labels(fig, grid, letters='ABCDEFGHIJKL', size=10):
    """面板字母左上角对齐（粗体大写 A, B, C...，符合 Discover Oncology 规范）。"""
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    bb = {id(a): inv.transform_bbox(a.get_tightbbox(rnd)) for row in grid for a in row if a is not None}
    ncol = max(len(row) for row in grid)
    xs = [min(bb[id(row[c])].x0 for row in grid if c < len(row) and row[c] is not None) for c in range(ncol)]
    ys = [max(bb[id(a)].y1 for a in row if a is not None) for row in grid]
    k = 0
    for i, row in enumerate(grid):
        for c, a in enumerate(row):
            if a is None:
                continue
            fig.text(max(0.004, xs[c] - .005), min(0.996, ys[i] + .004), letters[k],
                     fontsize=size, weight='bold', ha='right', va='top')
            k += 1


def km(t, e):
    """Kaplan–Meier 及 Greenwood log-log 95% CI，返回阶梯数组 (time, S, lo, hi)。"""
    S, var = 1., 0.
    xs, ss, lo, hi = [0.], [1.], [1.], [1.]
    for u in np.unique(t[e]):
        n = (t >= u).sum(); d = ((t == u) & e).sum()
        S *= 1 - d / n
        if n > d:
            var += d / (n * (n - d))
        if 0 < S < 1:
            se = np.sqrt(var) / abs(np.log(S)); c = np.log(-np.log(S))
            l, h = np.exp(-np.exp(c + 1.96 * se)), np.exp(-np.exp(c - 1.96 * se))
        else:
            l = h = S
        xs.append(u); ss.append(S); lo.append(l); hi.append(h)
    return np.array(xs), np.array(ss), np.array(lo), np.array(hi)


def logrank(t, e, g):
    O = Ex = V = 0.
    for u in np.unique(t[e]):
        at = t >= u; n = at.sum(); n1 = (at & g).sum()
        d = ((t == u) & e).sum(); d1 = ((t == u) & e & g).sum()
        O += d1; Ex += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    x2 = (O - Ex) ** 2 / V
    return x2, float(chi2.sf(x2, 1))


def fmt_p(p):
    return 'P < 0.001' if p < 0.001 else f'P = {p:.3f}'
