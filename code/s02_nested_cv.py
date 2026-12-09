"""步骤 2：重复嵌套交叉验证（外层 5×5，内层 3 折）+ 全样本最终拟合。

每个外层任务：
  内层 3 折上拟合全部 2410 个配置 → 内层 OOF 概率 → 各工作流按选择规则定配置、
  全局再选一个 AUTO → 外层训练集重拟合 → 以内层 OOF 拟合再校准 → 预测外层测试折。
final 任务（rep=fold=-1）：训练集=测试集=全部 160 例，用于最终模型与解释。
结果写入 PRIVATE/tasks/{OS|PFS}_{rep}_{fold}.joblib，汇总为 PRIVATE/oof.joblib。

用法：python s02_nested_cv.py [--jobs 26] [--pilot] [--collect-only]
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import argparse, json, time
import numpy as np
import joblib
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
import icc_config as C
import icc_models as M
import icc_validation as V
from icc_stepcox import fit_stepcox
from s01_data import load

TASKS = C.PRIVATE / 'tasks'
KEEP_BUNDLES = {'OS': [C.MAIN['OS']], 'PFS': [C.MAIN['PFS'], C.PFS_ALT]}


def fit_config(inp, op, a, y, seed):
    if op['algorithm'] == 'stepcox':
        return dict(alg='stepcox', model=fit_stepcox(a, y, inp.enc.groups))
    return M.fit_learner(op['algorithm'], op, a, y, seed)


def config_fields(inp, mask, fit):
    if fit['alg'] == 'stepcox':
        return list(fit['model'].selected_fields)
    return list(dict.fromkeys(inp.enc.sources[mask]))


def run_task(outcome, rep, fold, tr, te, final=False):
    with threadpool_limits(limits=1):
        return _run(outcome, rep, fold, tr, te, final)


def _run(outcome, rep, fold, tr, te, final):
    name = f'{outcome}_{rep}_{fold}'; target = TASKS / f'{name}.joblib'
    if target.exists():
        return name
    t0 = time.time(); x, y = load(); yy = y[outcome][tr]
    train, test = x.iloc[tr], x.iloc[te]
    seed = V.task_seed(outcome, rep, fold, final)
    reg = M.REGISTRY
    preds = {w: np.full((len(train), len(ops), 3), np.nan) for w, ops in reg.items()}
    nfield = {w: np.full((3, len(ops)), np.nan) for w, ops in reg.items()}
    wc = np.full((len(train), 3), np.nan); wt = wc.copy(); ifold = np.full(len(train), -1, int)
    errors, trace, nfit = [], [], 0

    # ---- 内层：全部配置的 OOF 概率
    for k, (it, iv) in enumerate(V.inner_folds(yy, seed)):
        wc[iv], wt[iv] = V.ipcw(yy[it], yy[iv]); ifold[iv] = k
        inp = V.FoldInputs(train.iloc[it], train.iloc[iv], yy[it], seed + k)
        trace += [dict(inner_fold=k, **r) for r in inp.trace]; errors += [dict(inner_fold=k, **r) for r in inp.errors]
        memo = {}     # 相同输入列 + 相同学习器参数只拟合一次
        for w, ops in reg.items():
            for j, op in enumerate(ops):
                try:
                    mask, a, b = inp.matrices(op)
                    key = (mask.tobytes(), json.dumps({q: v for q, v in op.items() if q not in ('selector', 'subset')}, sort_keys=True))
                    if key not in memo:
                        try:
                            fit = fit_config(inp, op, a, yy[it], seed + k)
                            memo[key] = (M.event_prob(fit, b), len(config_fields(inp, mask, fit))); nfit += 1
                        except Exception as e:
                            memo[key] = e
                    if isinstance(memo[key], Exception):
                        raise memo[key]
                    preds[w][iv, j] = memo[key][0]; nfield[w][k, j] = memo[key][1]
                except Exception as e:
                    errors.append(dict(stage='inner_fit', inner_fold=k, workflow=w, configuration=j,
                                       error=type(e).__name__ + ': ' + str(e)[:220]))
    assert np.isfinite(wc).all() and np.isfinite(wt).all() and (ifold >= 0).all()

    # ---- 外层训练集
    inp = V.FoldInputs(train, test, yy, seed)
    trace += [dict(inner_fold='fulltrain', **r) for r in inp.trace]; errors += [dict(inner_fold='fulltrain', **r) for r in inp.errors]
    owc, owt = V.ipcw(yy, y[outcome][te])
    scores, counts = {}, {}
    for w, ops in reg.items():
        for j in range(len(ops)):
            p = preds[w][:, j]
            scores[(w, j)] = V.auc_brier(p, wc, wt, ifold) if np.isfinite(p).all() else (np.nan, np.nan)
            counts[(w, j)] = float(np.mean(nfield[w][:, j]))
    done = {}

    def refit(key):
        if key in done:
            if isinstance(done[key], Exception):
                raise done[key]
            return done[key]
        w, j = key; op = reg[w][j]
        try:
            mask, a, b = inp.matrices(op); fit = fit_config(inp, op, a, yy, seed)
            raw, raw_tr = M.event_prob(fit, b), M.event_prob(fit, a)
            cal = M.fit_recalibration(preds[w][:, j], wc, wt)
            pred, pred_tr = M.recalibrate(raw, cal), M.recalibrate(raw_tr, cal)
            fields = config_fields(inp, mask, fit); used = M.used_fields(fit, inp.enc.sources[mask])
            res = dict(pred=pred, raw=raw, raw_train=raw_tr, pred_train=pred_tr,
                       train_median_risk=float(np.median(pred_tr[:, 2])), fields=fields, n_fields=len(fields),
                       active_fields=used, n_active_fields=len(used), option=op, configuration=j, calibration=cal,
                       inner_auc=scores[key][0], inner_brier=scores[key][1], **V.train_concordance(yy, raw_tr[:, 2]))
            bundle = dict(encoder=inp.enc, mask=mask, fit=fit, option=op, calibration=cal, fields=fields,
                          active_fields=used, groups=inp.enc.groups)
            done[key] = (res, bundle); return done[key]
        except Exception as e:
            done[key] = e
            errors.append(dict(stage='outer_fit', workflow=w, configuration=j, error=type(e).__name__ + ': ' + str(e)[:240]))
            raise

    results, bundles, chosen = {}, {}, {}
    for w, ops in reg.items():                       # 每个工作流各自选配置
        left = [(w, j) for j in range(len(ops))]; chosen[w] = None
        while any(np.isfinite(scores[k][0]) for k in left):
            k = V.pick(scores, left, counts)
            try:
                results[w], bundles[w] = refit(k); chosen[w] = k[1]; break
            except Exception:
                left.remove(k)
    left = list(scores); winner = None               # AUTO：全部配置统一比较
    while any(np.isfinite(scores[k][0]) for k in left):
        k = V.pick(scores, left, counts)
        try:
            auto_res, auto_bundle = refit(k); winner, auto_j = k; break
        except Exception:
            left.remove(k)
    if winner is None:
        raise ValueError('No globally valid model')
    results[C.AUTO] = auto_res.copy()
    tunings = [dict(workflow=w, configuration=j, subset=reg[w][j]['subset'], inner_auc=s[0], inner_brier=s[1],
                    n_fields=counts[(w, j)], selected_for_workflow=chosen[w] == j,
                    selected_for_AUTO=(w == winner and j == auto_j)) for (w, j), s in scores.items()]
    out = dict(outcome=outcome, repeat=rep, fold=fold, final=final, winner=winner, winner_configuration=auto_j,
               train_idx=np.asarray(tr), test_idx=np.asarray(te), wc=owc, wt=owt, train_km=V.km_event_prob(yy),
               results=results, tunings=tunings, errors=errors, rfe_trace=trace, inner_wc=wc, inner_wt=wt,
               inner_fold=ifold, auto_inner_raw=preds[winner][:, auto_j], fit_count=nfit, seconds=time.time() - t0)
    if final:
        out['bundles'] = {w: bundles[w] for w in KEEP_BUNDLES[outcome]}
        out['bundles'][C.AUTO] = auto_bundle
        out['inner_pred'] = {w: preds[w] for w in KEEP_BUNDLES[outcome]}
    tmp = target.with_suffix('.partial'); joblib.dump(out, tmp, compress=3); os.replace(tmp, target)
    print('DONE', name, 'seconds', round(time.time() - t0), 'fits', nfit, 'winner', winner, flush=True)
    return name


def collect():
    x, y = load(); n = len(x); wfs = list(M.REGISTRY) + [C.AUTO]
    pred = {(o, w): np.full((5, n, 3), np.nan) for o in C.OUTCOMES for w in wfs}
    raw = {k: np.full_like(v, np.nan) for k, v in pred.items()}
    W = {o: dict(wc=np.full((5, n, 3), np.nan), wt=np.full((5, n, 3), np.nan), fold=np.full((5, n), -1, int),
                 reference=np.full((5, n, 3), np.nan), coverage=np.zeros((5, n), int)) for o in C.OUTCOMES}
    selected = []
    for o in C.OUTCOMES:
        for rep, fold, tr, te in V.outer_folds(x, y[o]):
            t = joblib.load(TASKS / f'{o}_{rep}_{fold}.joblib')
            assert np.array_equal(t['train_idx'], tr) and np.array_equal(t['test_idx'], te)
            W[o]['coverage'][rep, te] += 1; W[o]['wc'][rep, te] = t['wc']; W[o]['wt'][rep, te] = t['wt']
            W[o]['fold'][rep, te] = fold; W[o]['reference'][rep, te] = t['train_km']
            for w, r in t['results'].items():
                pred[(o, w)][rep, te] = r['pred']; raw[(o, w)][rep, te] = r['raw']
                selected.append(dict(outcome=o, repeat=rep, fold=fold, workflow=w, winner=t['winner'],
                                     configuration=r['configuration'], n_fields=r['n_fields'],
                                     n_active_fields=r['n_active_fields'], fields='|'.join(r['fields']),
                                     active_fields='|'.join(r['active_fields']),
                                     train_cindex=r['train_cindex'], inner_auc=r['inner_auc'], inner_brier=r['inner_brier']))
    assert all((W[o]['coverage'] == 1).all() for o in C.OUTCOMES)
    joblib.dump(dict(pred=pred, raw=raw, W=W, workflows=wfs), C.PRIVATE / 'oof.joblib', compress=3)
    import pandas as pd
    C.TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selected).to_csv(C.TABLES / 'S01_外层各折入选配置.csv', index=False, encoding='utf-8-sig')
    print('COLLECTED oof.joblib')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', type=int, default=26)
    ap.add_argument('--pilot', action='store_true'); ap.add_argument('--collect-only', action='store_true')
    args = ap.parse_args()
    TASKS.mkdir(parents=True, exist_ok=True)
    if args.collect_only:
        collect(); return
    x, y = load(); tasks = []
    for o in C.OUTCOMES:
        for rep, fold, tr, te in V.outer_folds(x, y[o]):
            if not args.pilot or (rep == 0 and fold == 0):
                tasks.append((o, rep, fold, tr, te, False))
        if not args.pilot:
            tasks.append((o, -1, -1, np.arange(len(x)), np.arange(len(x)), True))
    tasks.sort(key=lambda t: not t[5])              # final 任务先启动
    Parallel(n_jobs=args.jobs)(delayed(run_task)(*t) for t in tasks)
    if not args.pilot:
        collect()


if __name__ == '__main__':
    main()
