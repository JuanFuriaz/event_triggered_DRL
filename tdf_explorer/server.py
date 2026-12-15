"""Local web explorer for the trading-date fraction experiment.

Run from FinRLCode/event_triggered_DRL:
    uv run --frozen python -m tdf_explorer.server [--port 8765]
then open http://127.0.0.1:8765

Any cell (policy @ schedule) minus any other cell, for any metric, valuation and subset of
families, windows, algorithms and seeds. The paired differences, the block aggregation (draws,
then algorithms) and the t intervals reuse the frozen analysis code of
utils/trading_date_fraction.py, so with the full grid the prespecified Q1-Q4 values are
reproduced exactly. Everything else is exploratory and unadjusted (no Holm).
Policy B (the daily benchmark, addendum B in docs/experiments/trading_date_fraction_addendum_benchmark.md)
is loaded from tdf_runs_benchmark.csv when present; every B view is exploratory.
Binds to 127.0.0.1 only; reads tables_mv2boll/trading_date_fraction/v1/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import trading_date_fraction as tdf  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLES = ROOT / 'tables_mv2boll' / 'trading_date_fraction' / 'v1'
SCHEDULES = ('daily', 'crossover') + tdf.LABELS          # daily, crossover, f10..f80, obs
CURVE_LABELS = tdf.CURVE                                 # f10..f80, daily
CURVE_X = {lab: int(round(100 * v)) for lab, v in tdf.CURVE_F.items()}
FAMILY_NAMES = {'moving_average': 'Moving average', 'bollinger': 'Bollinger'}
WINDOW_NAMES = {'w1': '2020', 'w4': '2022', 'w3': '2025'}
POLICY_NAMES = {'DI': 'D·I (daily training, Indicators)',
                'DC': 'D·C (daily training, Indicators & crossovers)',
                'EC': 'E·C (crossover-date training, Indicators & crossovers)',
                'RC': 'R·C (random-date training, Indicators & crossovers)',
                'B': 'B (daily benchmark: daily training, ten indicators)'}
SCHEDULE_NAMES = {'daily': 'daily (100%)', 'crossover': 'crossover dates', 'f10': 'random 10%',
                  'f20': 'random 20%', 'f40': 'random 40%', 'f60': 'random 60%', 'f80': 'random 80%',
                  'obs': 'random, as many as crossover', 'curve': 'every fraction (curve)'}

# prespecified tests: (left policy, left schedule, right policy, right schedule) -> (question, contrast, statistics)
PRESPECIFIED = {('DC', 'curve', 'DI', 'curve'): ('Q1', 'DC-DI'),
                ('DI', 'curve', 'DI', 'daily'): ('Q2', 'DI@f-DI@daily'),
                ('DC', 'curve', 'DC', 'daily'): ('Q2', 'DC@f-DC@daily'),
                ('EC', 'curve', 'RC', 'curve'): ('Q3', 'EC-RC'),
                ('EC', 'crossover', 'RC', 'crossover'): ('Q3', 'EC-RC'),
                ('DI', 'obs', 'DI', 'crossover'): ('Q4', 'DI@obs-DI@crossover'),
                ('DC', 'obs', 'DC', 'crossover'): ('Q4', 'DC@obs-DC@crossover')}
# addendum B (exploratory, written before the benchmark rollouts): comparison -> code
ADDENDUM = {('B', 'curve', 'B', 'daily'): 'B1', ('DC', 'curve', 'B', 'curve'): 'B2',
            ('DI', 'curve', 'B', 'curve'): 'B2', ('B', 'obs', 'B', 'crossover'): 'B3'}
# the three-lines view: what the crossover inputs add, and each representation against the benchmark
LINES = [('DI', 'DC', 'D·I − D·C'), ('EC', 'RC', 'E·C − R·C'), ('RC', 'DC', 'R·C − D·C'), ('DC', 'B', 'D·C − B'), ('DI', 'B', 'D·I − B')]


def load_runs() -> pd.DataFrame:
    runs = pd.read_csv(TABLES / 'tdf_runs.csv', float_precision='round_trip')
    bench = TABLES / 'tdf_runs_benchmark.csv'
    if bench.exists():
        runs = pd.concat([runs, pd.read_csv(bench, float_precision='round_trip')], ignore_index=True)
    runs['all_cash'] = runs['all_cash'].astype(bool)
    return runs


def load_summary() -> pd.DataFrame:
    return pd.read_csv(TABLES / 'tdf_summary.csv')


def _clean(x):
    """JSON-safe floats (NaN -> None)."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def subset(runs, valuation, families, windows, algos, seeds):
    d = runs[(runs['valuation'] == valuation) & runs['family'].isin(families) & runs['window'].isin(windows)
             & runs['algo'].isin(algos) & runs['seed'].isin(seeds)].copy()
    d['valuation'] = 'corrected'      # the frozen pairing code analyses the 'corrected' rows only
    return d


def block_table(runs, left_policy, left_sched, right_policy, right_sched):
    """Block values (family, window, seed, label, metric, value, n_pairs, n_dropped_pairs) of
    left cell - right cell, via the frozen paired_differences/block_values. 'curve' means the same
    trading-date fraction on that side at every point of CURVE_LABELS."""
    sign = 1.0
    lp, ls, rp, rs = left_policy, left_sched, right_policy, right_sched
    if ls != 'curve' and rs == 'curve':                    # put the varying side on the left
        lp, ls, rp, rs, sign = rp, rs, lp, ls, -1.0
    if ls == 'curve':
        labels, ref = CURVE_LABELS, (None if rs == 'curve' else rs)
    else:
        labels, ref = (ls,), (None if rs == ls else rs)
    spec = tdf._spec('E', 'explore', lp, rp, labels, ref=ref, curve=False)
    pairs = tdf.paired_differences(runs, [spec])
    bv = tdf.block_values(pairs)
    bv['value'] = sign * bv['value']
    return bv, pairs


def contrast_payload(runs, q):
    metric = q['metric']
    bv, pairs = block_table(runs, q['left_policy'], q['left_sched'], q['right_policy'], q['right_sched'])
    bv = bv[bv['metric'] == metric]
    if q.get('combine') and set(q['families']) == set(tdf.FAMILIES):
        # Both families share market windows and seeds. Give each half the block weight.
        keys = ['window', 'seed', 'label']
        by_family = bv.pivot(index=keys, columns='family', values='value')
        combined = by_family[list(tdf.FAMILIES)].mean(axis=1, skipna=False).rename('value')
        counts = bv.groupby(keys)[['n_pairs', 'n_dropped_pairs']].sum()
        extra = counts.join(combined).reset_index().assign(family='combined', metric=metric)
        bv = pd.concat([bv, extra], ignore_index=True)
    is_curve = 'curve' in (q['left_sched'], q['right_sched'])
    out = {'curve': is_curve, 'families': {}}
    for fam, g in bv.groupby('family', sort=False):
        fam_out = {'points': [], 'level': None, 'trend': None, 'blocks': []}
        labels = list(CURVE_LABELS) if is_curve else list(g['label'].unique())
        val = g.pivot(index=['window', 'seed'], columns='label', values='value')
        for lab in labels:
            gl = g[g['label'] == lab]
            pooled = tdf.contrast(gl['value'])
            per_window = {w: tdf.contrast(gl[gl['window'] == w]['value']) for w in tdf.WINDOWS if (gl['window'] == w).any()}
            fam_out['points'].append({'label': lab, 'x': CURVE_X.get(lab), 'pooled': pooled, 'windows': per_window,
                                      'n_pairs': int(gl['n_pairs'].sum()),
                                      'n_dropped_pairs': int(gl['n_dropped_pairs'].sum())})
        if is_curve:
            y = val[list(CURVE_LABELS)].to_numpy()
            x = np.array([tdf.CURVE_F[lab] for lab in CURVE_LABELS])
            xc = x - x.mean()
            level = pd.Series(y[:, :5].mean(axis=1), index=val.index)
            trend = pd.Series((xc * y).sum(axis=1) / (xc ** 2).sum() * 0.1, index=val.index)
            for name, s in (('level', level), ('trend', trend)):
                fam_out[name] = {'pooled': tdf.contrast(s.values),
                                 'windows': {w: tdf.contrast(s.xs(w, level='window').values)
                                             for w in tdf.WINDOWS if w in s.index.get_level_values('window')}}
            summary_series = level
        else:
            summary_series = val[labels[0]]
        fam_out['blocks'] = [{'window': w, 'seed': int(s), 'value': v} for (w, s), v in summary_series.items()]
        out['families'][fam] = fam_out
    return out


def levels_payload(runs, metric):
    """Mean metric per policy x schedule: mean over draws, then algorithms, then blocks (t interval over blocks)."""
    scale = tdf.METRICS[metric][0]
    d = runs.copy()
    d[metric] = d[metric] * scale
    per_algo = d.groupby(['family', 'window', 'seed', 'algo', 'policy', 'label'])[metric].mean()
    block = per_algo.groupby(['family', 'window', 'seed', 'policy', 'label']).mean().reset_index()
    out = {}
    for fam in [f for f in tdf.FAMILIES if f in set(block['family'])]:
        g = block[block['family'] == fam]
        cells = {}
        for (pol, lab), h in g.groupby(['policy', 'label']):
            cells[f'{pol}|{lab}'] = tdf.contrast(h[metric])
        out[fam] = cells
    return out


def prespecified_rows(summary, q, full_grid):
    key = (q['left_policy'], q['left_sched'], q['right_policy'], q['right_sched'])
    if key not in PRESPECIFIED or not full_grid:
        return None
    question, name = PRESPECIFIED[key]
    s = summary[(summary['question'] == question) & (summary['contrast'] == name) & (summary['metric'] == q['metric'])
                & (summary['scope'] == 'pooled') & summary['tested']]
    if question == 'Q3':
        stats = ['crossover_point'] if q['left_sched'] == 'crossover' else ['level', 'trend']
        s = s[s['statistic'].isin(stats)]
    return {'question': question, 'contrast': name,
            'rows': s[['family', 'statistic', 'estimate', 'ci_low', 'ci_high', 'p', 'p_holm', 'holm_m']].to_dict('records')}


class App:
    def __init__(self):
        self.runs = load_runs()
        self.summary = load_summary()
        self.plotly_js = (Path(__import__('plotly').__file__).parent / 'package_data' / 'plotly.min.js').read_bytes()
        self.meta = {'metrics': {m: {'unit': u, 'scale': s} for m, (s, u) in tdf.METRICS.items()},
                     'families': FAMILY_NAMES, 'windows': WINDOW_NAMES, 'algos': list(tdf.ALGOS),
                     'seeds': list(tdf.SEEDS), 'policies': POLICY_NAMES, 'schedules': SCHEDULE_NAMES,
                     'valuations': ['corrected', 'legacy'], 'n_runs': int(len(self.runs)),
                     'prespecified': [list(k) for k in PRESPECIFIED],
                     'addendum': [list(k) + [v] for k, v in ADDENDUM.items()],
                     'has_benchmark': bool((self.runs['policy'] == 'B').any()),
                     'lines': [list(x) for x in LINES]}

    def parse(self, qs):
        def lst(name, default):
            v = qs.get(name, [''])[0]
            return [x for x in v.split(',') if x] if v else list(default)
        q = {'combine': qs.get('combine', ['0'])[0] == '1', 'metric': qs.get('metric', ['Return%'])[0], 'valuation': qs.get('valuation', ['corrected'])[0],
             'families': lst('families', tdf.FAMILIES), 'windows': lst('windows', tdf.WINDOWS),
             'algos': lst('algos', tdf.ALGOS), 'seeds': [int(s) for s in lst('seeds', tdf.SEEDS)],
             'left_policy': qs.get('left_policy', ['DC'])[0], 'left_sched': qs.get('left_sched', ['curve'])[0],
             'right_policy': qs.get('right_policy', ['DI'])[0], 'right_sched': qs.get('right_sched', ['curve'])[0]}
        if q['metric'] not in tdf.METRICS or q['valuation'] not in ('corrected', 'legacy'):
            raise ValueError('unknown metric or valuation')
        for side in ('left', 'right'):
            if q[f'{side}_policy'] not in POLICY_NAMES or q[f'{side}_sched'] not in SCHEDULE_NAMES:
                raise ValueError(f'unknown {side} cell')
        q['full_grid'] = (set(q['families']) == set(tdf.FAMILIES) and set(q['windows']) == set(tdf.WINDOWS)
                          and set(q['algos']) == set(tdf.ALGOS) and set(q['seeds']) == set(tdf.SEEDS)
                          and q['valuation'] == 'corrected')
        return q

    def contrast(self, qs):
        q = self.parse(qs)
        if (q['left_policy'], q['left_sched']) == (q['right_policy'], q['right_sched']):
            raise ValueError('left and right cell are the same')
        runs = subset(self.runs, q['valuation'], q['families'], q['windows'], q['algos'], q['seeds'])
        if runs.empty:
            raise ValueError('the filters select no runs')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = contrast_payload(runs, q)
        res['query'] = {k: v for k, v in q.items()}
        res['prespecified'] = prespecified_rows(self.summary, q, q['full_grid'])
        res['addendum'] = ADDENDUM.get((q['left_policy'], q['left_sched'], q['right_policy'], q['right_sched']))
        res['unit'] = tdf.METRICS[q['metric']][1]
        return res

    def lines(self, qs):
        """The three curves of LINES for every selected family (each via contrast_payload)."""
        q = self.parse(qs)
        if not (self.runs['policy'] == 'B').any():
            raise ValueError('no benchmark runs loaded (tdf_runs_benchmark.csv)')
        runs = subset(self.runs, q['valuation'], q['families'], q['windows'], q['algos'], q['seeds'])
        if runs.empty:
            raise ValueError('the filters select no runs')
        out = {'unit': tdf.METRICS[q['metric']][1], 'lines': []}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for left, right, name in LINES:
                qq = {**q, 'left_policy': left, 'left_sched': 'curve', 'right_policy': right, 'right_sched': 'curve'}
                out['lines'].append({'name': name, 'left': left, 'right': right, **contrast_payload(runs, qq)})
        out['query'] = q
        return out

    def levels(self, qs):
        q = self.parse(qs)
        runs = subset(self.runs, q['valuation'], q['families'], q['windows'], q['algos'], q['seeds'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return {'levels': levels_payload(runs, q['metric']), 'unit': tdf.METRICS[q['metric']][1]}

    def prespecified_table(self):
        s = self.summary[self.summary['tested']]
        return {'rows': s[['question', 'metric', 'family', 'contrast', 'statistic', 'estimate', 'ci_low', 'ci_high',
                           'p', 'p_holm', 'holm_m']].to_dict('records')}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(_clean(obj), allow_nan=False).encode(), 'application/json')

        def do_GET(self):
            url = urlparse(self.path)
            qs = parse_qs(url.query)
            try:
                if url.path in ('/', '/index.html'):
                    self._send(200, (HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
                elif url.path == '/plotly.min.js':
                    self._send(200, app.plotly_js, 'application/javascript')
                elif url.path == '/api/meta':
                    self._json(app.meta)
                elif url.path == '/api/contrast':
                    self._json(app.contrast(qs))
                elif url.path == '/api/lines':
                    self._json(app.lines(qs))
                elif url.path == '/api/levels':
                    self._json(app.levels(qs))
                elif url.path == '/api/prespecified':
                    self._json(app.prespecified_table())
                else:
                    self._send(404, b'not found', 'text/plain')
            except ValueError as e:
                self._json({'error': str(e)}, 400)
            except Exception as e:  # noqa: BLE001
                self._json({'error': f'{type(e).__name__}: {e}'}, 500)

        def log_message(self, fmt, *args):
            pass
    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--port', type=int, default=int(os.environ.get('TDF_EXPLORER_PORT', 8765)))
    args = ap.parse_args(argv)
    app = App()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(app))
    print(f'TDF explorer: {app.meta["n_runs"]:,} runs loaded; open http://127.0.0.1:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
