"""一键从 rawdata 重跑全部分析与图表（顺序执行；s02 为长任务，已完成的任务文件会跳过）。

用法：python run_all.py [--jobs 26] [--from s04]
"""
import argparse
import subprocess
import sys
import time

STEPS = [('s01', ['s01_data.py']), ('s02', ['s02_nested_cv.py', '--jobs', '{jobs}']), ('s03', ['s03_simple_models.py']),
         ('s04', ['s04_evaluate.py']), ('s05', ['s05_final_shap.py']), ('s06', ['s06_within_stage.py']),
         ('s07', ['s07_landmark.py']), ('s08', ['s08_figures.py']), ('s09', ['s09_table1.py'])]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', default='26'); ap.add_argument('--from', dest='start', default='s01')
    a = ap.parse_args(); started = False
    for key, cmd in STEPS:
        started = started or key == a.start
        if not started:
            continue
        t0 = time.time(); print(f'== {key}: {" ".join(cmd)}', flush=True)
        subprocess.run([sys.executable] + [c.format(jobs=a.jobs) for c in cmd], check=True)
        print(f'== {key} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
