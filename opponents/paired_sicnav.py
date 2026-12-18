"""SICNav 6x100 paired table (criteria.md "SICNav 评测预登记"): SICNav-np, S0sw-TT s42, SGE-L2-B s42 on the same cases
20000-20099 (partial: whatever SICNav cases exist). Diff = row - column, pp, case-paired bootstrap 10000 seed 0, 95% CI
(ci / vec as in arch/B2/v2/paired_l2b_table.py).
usage: python paired_sicnav.py SICNAV_DIR   (SICNAV_DIR holds shard*/<scene>.jsonl pulled from school)"""
import glob
import json
import sys

import numpy as np

A = '/path/to/work/q1nav/arch'
SC = ['y05_v15', 'y0_v15', 'y05_vmix', 'y1_v15', 'y05_v0518', 'y05_v05']
CASES = list(range(20000, 20100))


def load(path):
    r = {}
    for l in open(path):
        j = json.loads(l); r[j['case']] = j
    return r


def ci(x):
    rng = np.random.default_rng(0); bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1) * 100
    return x.mean() * 100, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def vec(X, Y, out, c): return np.array([(X[i]['outcome'] == out) - (Y[i]['outcome'] == out) for i in c], float)


def cell(X, Y, c): return '  '.join('%s %+5.1f [%+5.1f,%+5.1f]' % ((k[0],) + ci(vec(X, Y, k, c))) for k in ('success', 'collision', 'timeout'))


def sct(X, c): return '%3d/%3d/%3d' % tuple(sum(X[i]['outcome'] == k for i in c) for k in ('success', 'collision', 'timeout'))


def main(d):
    print('# SICNav-np vs S0sw-TT s42 vs SGE-L2-B s42, cases 20000-20099 (S/C/T; diff = row - col, pp, 95% CI)\n')
    complete = True
    for s in SC:
        f = glob.glob(f'{d}/shard*/{s}.jsonl')
        if not f:
            print(f'## {s}: no SICNav file\n'); complete = False; continue
        S, T, L = load(f[0]), load(f'{A}/S0swTT/eval_s42/{s}.jsonl'), load(f'{A}/B2/v2/eval_sgel2b/{s}.jsonl')
        assert set(CASES) <= set(T) and set(CASES) <= set(L), s
        c = sorted(set(S) & set(CASES)); assert set(S) <= set(CASES), s
        complete &= c == CASES
        print(f'## {s} n={len(c)}  SICNav {sct(S, c)}  TT {sct(T, c)}  L2-B {sct(L, c)}')
        if c:
            print(f'  SICNav - TT  : {cell(S, T, c)}\n  SICNav - L2-B: {cell(S, L, c)}\n  L2-B - TT    : {cell(L, T, c)}')
        print()
    print('complete' if complete else '(PARTIAL)')


if __name__ == '__main__':
    main(sys.argv[1])
