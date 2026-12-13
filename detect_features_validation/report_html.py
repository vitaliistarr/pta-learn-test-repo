"""Self-contained HTML report (plotly.js embedded, works offline) for run_validation.py."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs
    from plotly.subplots import make_subplots
except ImportError:  # charts are skipped, tables still render
    go = None

PUBLIC, REPO, PARALLEL = "#d1495b", "#2b6cb0", "#2f9e44"
PALETTE = ["#2b6cb0", "#d1495b", "#2f9e44", "#e67700", "#7048e8", "#0c8599", "#c2255c", "#5c940d", "#495057"]
REGIME_NAMES = ["Radial", "Linear-up", "Linear-down", "Boundary", "WBS"]
REGIME_COLORS = ["green", "maroon", "orange", "navy", "blue"]      # pta-learn's own regime colours

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#5f6b7a;--line:#e3e7ec;--ok:#2f9e44;--okbg:#e6f6ea;
--bad:#c92a2a;--badbg:#fdecec;--warn:#b35c00;--warnbg:#fff4e0;--accent:#2b6cb0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{background:#18202e;color:#fff;padding:28px 32px}header h1{margin:0 0 4px;font-size:24px}
header p{margin:0;color:#b8c2d0}main{max-width:1320px;margin:0 auto;padding:24px 20px 60px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px 22px;margin:18px 0}
h2{margin:0 0 4px;font-size:18px}h3{margin:18px 0 6px;font-size:15px}.sub{color:var(--muted);margin:0 0 12px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:24px;font-weight:650;margin-top:2px}.kpi .l{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.kpi .d{color:var(--muted);font-size:12px;overflow-wrap:anywhere}.kpi.ok{border-left:4px solid var(--ok)}.kpi.bad{border-left:4px solid var(--bad)}
.kpi.info{border-left:4px solid var(--accent)}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-weight:600;font-size:12px}
.pill.ok{background:var(--okbg);color:var(--ok)}.pill.bad{background:var(--badbg);color:var(--bad)}
.pill.warn{background:var(--warnbg);color:var(--warn)}.pill.mute{background:#eef1f4;color:var(--muted)}
.verdict{font-size:15px;padding:4px 14px;margin-left:10px;vertical-align:middle}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{background:#f1f3f6;position:sticky;top:0;cursor:pointer;user-select:none}th:hover{background:#e6eaf0}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}.tablewrap{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:8px}
tr:hover td{background:#f8fafc}input.filter{padding:6px 10px;border:1px solid var(--line);border-radius:6px;width:280px;margin:4px 0 10px}
.good{color:var(--ok);font-weight:600}.poor{color:var(--bad);font-weight:600}.even{color:var(--muted)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.note{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:10px 12px;color:var(--muted);margin:8px 0}
code{background:#eef1f4;padding:1px 5px;border-radius:4px;font-size:12px;overflow-wrap:anywhere}
details{border:1px solid var(--line);border-radius:8px;margin:8px 0;padding:0 12px}details[open]{padding-bottom:10px}summary{cursor:pointer;padding:9px 0;font-weight:600}
ul.changes{margin:6px 0 0 18px;padding:0}ul.changes li{margin:3px 0}footer{color:var(--muted);font-size:12px;margin-top:20px}
"""

JS = """
function sortTable(th){const t=th.closest('table'),i=[...th.parentNode.children].indexOf(th),b=t.tBodies[0];
const asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';const rows=[...b.rows];
rows.sort((a,c)=>{const x=a.cells[i].dataset.v??a.cells[i].innerText,y=c.cells[i].dataset.v??c.cells[i].innerText;
const nx=parseFloat(x),ny=parseFloat(y);const r=(!isNaN(nx)&&!isNaN(ny))?nx-ny:x.localeCompare(y);return asc?r:-r});
rows.forEach(r=>b.appendChild(r))}
function filterTable(inp,id){const q=inp.value.toLowerCase();for(const r of document.getElementById(id).tBodies[0].rows)
r.style.display=r.innerText.toLowerCase().includes(q)?'':'none'}
"""


def _esc(x):
    return html.escape(str(x))


def _fig_html(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displaylogo": False, "responsive": True, "toImageButtonOptions": {"scale": 2}})


def _table(df, table_id, numeric=(), formats=None, cell_class=None, filter_box=False, html_cols=()):
    formats = formats or {}
    head = "".join(f'<th class="{"num" if c in numeric else ""}" onclick="sortTable(this)">{_esc(c)}</th>'
                   for c in df.columns)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            cls = ["num"] if c in numeric else []
            if cell_class:
                extra = cell_class(c, v, r)
                if extra:
                    cls.append(extra)
            data_v = ""
            if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
                data_v = f' data-v="{float(v)}"'
                text = formats.get(c, "{:,.3f}" if isinstance(v, (float, np.floating)) else "{:,}").format(v)
            else:
                text = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
            content = text if c in html_cols else _esc(text)
            cells.append(f'<td class="{" ".join(cls)}"{data_v}>{content}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    box = (f'<input class="filter" placeholder="Filter rows..." oninput="filterTable(this,\'{table_id}\')">'
           if filter_box else "")
    return (f'{box}<div class="tablewrap"><table id="{table_id}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _duration(seconds):
    return f"{seconds:.2f} s" if abs(seconds) >= 1 else f"{seconds * 1e3:.2f} ms"


def _kpi(label, value, detail="", kind="info"):
    return (f'<div class="kpi {kind}"><div class="l">{_esc(label)}</div><div class="v">{value}</div>'
            f'<div class="d">{detail}</div></div>')




def _speed_class(col, v, _row):
    if "speed-up" in col and isinstance(v, (float, np.floating)) and not pd.isna(v):
        return "good" if v >= 1.1 else "poor" if v < 0.9 else "even"
    return ""


def _speed_figure(timing):
    f = go.Figure()
    hover = ("%{customdata[0]}<br>%{customdata[1]} transients<br>public %{customdata[2]:.2f} s"
             "<br>repo %{customdata[3]:.2f} s<br>speed-up x%{y:.2f}<extra></extra>")
    for i, (scen, d) in enumerate(timing.groupby("scenario", sort=False)):
        color = PALETTE[i % len(PALETTE)]
        for col, t_col, symbol, label in (("speedup", "cand_s", "circle", "n_jobs=1"),
                                          ("speedup_parallel", "par_s", "diamond-open", "n_jobs")):
            if d[col].notna().any():
                f.add_trace(go.Scatter(
                    x=d["transients"] + np.random.default_rng(i).uniform(-0.25, 0.25, len(d)), y=d[col],
                    mode="markers", name=f"{scen} ({label})", legendgroup=scen,
                    marker=dict(color=color, symbol=symbol, size=9, line=dict(width=1.5, color=color)),
                    customdata=np.c_[d["group"], d["transients"], d["ref_s"], d[t_col]], hovertemplate=hover))
    f.add_hline(y=1, line_dash="dash", line_color="#888")
    f.update_layout(title="Speed-up per group (filled: sequential, open: n_jobs)", height=430,
                    xaxis_title="transients in the group", yaxis_title="public time / repo time",
                    template="plotly_white", margin=dict(t=50, l=60, r=20, b=50))
    return f


def _totals_figure(totals):
    lab = totals["kind"] + " / " + totals["scenario"]
    f = go.Figure()
    f.add_bar(x=lab, y=totals["ref_s"], name="public", marker_color=PUBLIC)
    f.add_bar(x=lab, y=totals["cand_s"], name="repo, n_jobs=1", marker_color=REPO)
    if totals["par_s"].notna().any():
        f.add_bar(x=lab, y=totals["par_s"], name="repo, n_jobs", marker_color=PARALLEL)
    f.update_layout(barmode="group", title="detect_features time by scenario (sum of groups)", height=400,
                    yaxis_title="seconds", template="plotly_white", margin=dict(t=50, l=60, r=20, b=90))
    return f


def _cold_figure(cold):
    c = pd.DataFrame(cold)
    f = go.Figure()
    for col, name, color in (("import_s", "import", "#adb5bd"), ("first_call_s", "first detect_features", PUBLIC),
                             ("second_call_s", "second detect_features", REPO)):
        f.add_bar(y=c["implementation"], x=c[col], name=name, orientation="h", marker_color=color)
    f.update_layout(barmode="group", height=260, title="Fresh Python process, 3 reference transients",
                    xaxis_title="seconds", template="plotly_white", margin=dict(t=50, l=10, r=20, b=50))
    return f


def _detection_figure(pl, max_transients=8):
    ref, cand = pl["ref"][:max_transients], pl["cand"][:max_transients]
    n = len(ref)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"transient {k + 1}" for k in range(n)],
                        horizontal_spacing=0.04, vertical_spacing=0.12)
    shown = set()
    for k, (a, b) in enumerate(zip(ref, cand)):
        r, c = k // cols + 1, k % cols + 1
        for frame, who, size, symbol in ((a, "public", 9, "circle-open"), (b, "repo", 4, "circle")):
            fr = frame.iloc[::2]
            for reg in sorted(fr["Regime"].dropna().unique()):
                d = fr[fr["Regime"] == reg]
                ri = int(reg)
                name = f"{REGIME_NAMES[ri] if 0 <= ri < 5 else reg} ({who})"
                fig.add_trace(go.Scatter(x=d["Log_time"], y=d["Log_pressure_derivative"], mode="markers", name=name,
                                         legendgroup=name, showlegend=name not in shown,
                                         marker=dict(size=size, symbol=symbol,
                                                     color=REGIME_COLORS[ri] if 0 <= ri < 5 else "#888",
                                                     line=dict(width=1)),
                                         hovertemplate=f"{name}<br>log t %{{x:.3f}}<br>log dp' %{{y:.3f}}<extra></extra>"),
                              row=r, col=c)
                shown.add(name)
    fig.update_layout(title=f"{pl['name']}: {pl['description']}"[:150], height=280 * rows + 70,
                      template="plotly_white", margin=dict(t=70, l=40, r=20, b=30), legend=dict(font=dict(size=11)))
    return fig


def write(out, run_info, groups, timing, totals, equality, detections, cold, edge_rows, fuzz_summary, ts_acc, plots):
    passed = run_info["passed"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    edges = pd.DataFrame(edge_rows)
    n_edge_ok = int(edges["status"].str.startswith("identical").sum()) if len(edges) else 0
    ref_i, cand_i = run_info["implementations"]
    n_jobs = run_info["args"]["n_jobs"]
    n_tr = sum(int(g["transients"]) for g in run_info["groups"])

    parts = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
             f"initial-scale=1'><title>detect_features validation</title><style>{CSS}</style>"]
    if go is not None:
        parts.append(f"<script>{get_plotlyjs()}</script>")
    parts.append(f"<script>{JS}</script></head><body>")
    parts.append(f"<header><h1>PatternRecognition.detect_features validation <span class='pill verdict "
                 f"{'ok' if passed else 'bad'}'>{'PASS' if passed else 'FAIL'}</span></h1><p>public pta-learn "
                 f"{_esc(ref_i['version'])} ({_esc(ref_i['detect_features'])}) vs repo {_esc(cand_i['version'])} "
                 f"({_esc(cand_i['detect_features'])}) &middot; {_esc(run_info['started'])} &middot; {len(groups)} groups, "
                 f"{n_tr} transients</p></header><main>")

    kp = [_kpi("Result checks", f"{n_ok}/{n_eq}", "outputs, distances, parameters, stable pattern",
               "ok" if n_ok == n_eq and n_eq else "bad")]
    if len(edges):
        kp.append(_kpi("Edge cases", f"{n_edge_ok}/{len(edges)}", "identical outcome incl. errors",
                       "ok" if n_edge_ok == len(edges) else "bad"))
    if fuzz_summary.get("count"):
        kp.append(_kpi("Random inputs", f"{fuzz_summary['identical']:,}/{fuzz_summary['count']:,}",
                       ", ".join(f"{v['count']} {k}" for k, v in fuzz_summary["by_kind"].items()),
                       "ok" if fuzz_summary["different"] == 0 else "bad"))
    if not timing.empty:
        r, c, p = timing["ref_s"].sum(), timing["cand_s"].sum(), timing["par_s"].sum()
        kp.append(_kpi("Sequential speed-up", f"x{r / c:.2f}", f"{_duration(r)} → {_duration(c)} over all groups"))
        if p > 0:
            kp.append(_kpi(f"With n_jobs={n_jobs}", f"x{r / p:.2f}",
                           f"{_duration(r)} → {_duration(p)} on {run_info['environment']['cpu_count']} CPUs"))
    if cold:
        cr = {("public" if "public" in x["implementation"] else "repo"): x for x in cold}
        if len(cr) == 2:
            kp.append(_kpi("New session, first call", f"{cr['public']['first_call_s']:.1f} → {cr['repo']['first_call_s']:.1f} s",
                           "fresh Python process, 3 reference transients"))
    parts.append(f"<div class='kpis'>{''.join(kp)}</div>")

    items = [
        "<b>Boundary detection:</b> <code>detect_boundary</code> fitted one scikit-learn <code>TheilSenRegressor</code> "
        "per rolling window (about half of the run time). <code>utils.theil_sen_rolling_slopes</code> computes the same "
        "estimator (all pairwise slopes, then the same spatial median iteration) for every window in one compiled call"
        + (f"; over {ts_acc['windows']:,} random windows its slopes differ from scikit-learn by at most "
           f"{ts_acc['max_abs_slope_diff']:.1g}, with {ts_acc['threshold_flips']} boundary decisions changed" if ts_acc else "") + ".",
        "<b>Distances and regime votes:</b> the per-window loops in <code>distance_calculation_logic</code> and "
        "<code>regime_detection</code> run as compiled kernels (<code>distance_calculation_kernel</code>, "
        "<code>accumulate_windows_kernel</code>) that reproduce NumPy's summation order, so distances are bit-identical.",
        "<b>Compile cost:</b> the old <code>_process_window</code> helper was compiled again in every new Python session; "
        "the new kernels are cached on disk by numba.",
        f"<b>Optional parallel run:</b> <code>detect_features(n_jobs=...)</code> optimizes transients in separate "
        "processes. The one value the sequential loop carries from one transient to the next (the smoothing window, "
        "lowered to 5 on short series) is tracked, and affected transients are re-run, so results stay identical. "
        "The default <code>n_jobs=1</code> is the original loop.",
        "<b>Unchanged:</b> the Bayesian search (scikit-optimize), filtering, regime combination, outputs and plots. "
        "The search is now most of the remaining time.",
    ]
    parts.append("<section><h2>What changed vs public pta-learn</h2><ul class='changes'>"
                 + "".join(f"<li>{i}</li>" for i in items) + "</ul></section>")

    if not timing.empty:
        parts.append("<section><h2>Speed</h2><p class='sub'>Each point is one group of transients; above the dashed "
                     "line the repo is faster. Times are <code>detect_features</code> only, after a warm-up call in the "
                     f"same process (medians of {run_info['args']['repeats']} run(s)).</p>")
        if go is not None:
            parts.append(f"<div class='grid2'><div>{_fig_html(_speed_figure(timing))}</div>"
                         f"<div>{_fig_html(_totals_figure(totals))}</div></div>")
            if cold:
                parts.append(_fig_html(_cold_figure(cold)))
        if cold:
            parts.append("<h3>Fresh Python process</h3><p class='sub'>A new interpreter imports pta-learn and calls "
                         "<code>detect_features</code> twice on the three Stable_Pattern reference transients (median "
                         "of runs after one run that fills numba's cache). The difference between the first and second "
                         "call is compile or cache-load time.</p>"
                         + _table(pd.DataFrame(cold), "cold", numeric=("runs", "import_s", "first_call_s",
                                                                       "second_call_s", "compile_overhead_s")))
        tt = totals.rename(columns={"ref_s": "public (s)", "cand_s": "repo (s)", "par_s": f"repo n_jobs={n_jobs} (s)",
                                    "speedup": "speed-up", "speedup_parallel": "speed-up n_jobs", "saved_s": "saved (s)"})
        parts.append("<h3>Totals</h3>" + _table(tt, "totals", numeric=[c for c in tt.columns if c not in ("kind", "scenario")],
                                                formats={"speed-up": "x{:.2f}", "speed-up n_jobs": "x{:.2f}"},
                                                cell_class=_speed_class))
        ok = equality.groupby("group")["equal"].all() if len(equality) else pd.Series(dtype=bool)
        per = timing.assign(result=timing["group"].map(lambda g: "identical" if ok.get(g, False) else "DIFFERS"))
        per = per.rename(columns={"ref_s": "public (s)", "cand_s": "repo (s)", "par_s": f"repo n_jobs={n_jobs} (s)",
                                  "speedup": "speed-up", "speedup_parallel": "speed-up n_jobs", "saved_s": "saved (s)"})
        per = per.drop(columns=["ref_best_s", "cand_best_s"])
        parts.append("<h3>Per group</h3><p class='sub'>Click a header to sort; type to filter.</p>" + _table(
            per, "pergroup", numeric=("transients", "n_points", "public (s)", "repo (s)", f"repo n_jobs={n_jobs} (s)",
                                      "speed-up", "speed-up n_jobs", "saved (s)"),
            formats={"speed-up": "x{:.2f}", "speed-up n_jobs": "x{:.2f}"}, cell_class=_speed_class, filter_box=True))
        parts.append("</section>")

    if go is not None and plots:
        parts.append("<section><h2>Detected flow regimes: public vs repo</h2><p class='sub'>Large open circles: public "
                     "pta-learn. Small dots: this repository. Colours are pta-learn's regime colours, so a dot inside a "
                     "circle of the same colour means the same regime was detected. Every second point is drawn. "
                     "Click legend entries to hide a regime.</p>")
        for pl in plots:
            parts.append(_fig_html(_detection_figure(pl)))
        parts.append("</section>")

    parts.append("<section><h2>Result checks</h2><p class='sub'>For every group, public pta-learn's "
                 "<code>detect_features</code> is compared with the repo's, sequentially and with "
                 f"<code>n_jobs={n_jobs}</code>: each output frame and distance frame (values, dtypes, index, columns), "
                 "each optimized parameter set, and the stable-pattern result (<code>get_stable_pattern</code>: "
                 "recognized flag, intervals, confidence) for groups of up to "
                 f"{run_info['args']['stable_pattern_max']} transients. Exact equality, no tolerance.</p>")
    if len(equality):
        summ = equality.groupby(["comparison", "check"], sort=False).agg(
            checks=("equal", "size"), identical=("equal", "sum")).reset_index()
        parts.append(_table(summ, "eqsummary", numeric=("checks", "identical")))
        fails = equality[~equality["equal"].astype(bool)]
        if len(fails):
            parts.append("<h3>Differences</h3>" + _table(fails, "fails"))
    if len(detections):
        parts.append("<h3>Detections per transient</h3><p class='sub'>The regimes public pta-learn detected, with "
                     "their log-time ranges, and whether the repo's output frame is identical.</p>"
                     + _table(detections, "detections", numeric=("transient", "points"), filter_box=True))
    parts.append("</section>")

    if len(edges):
        e = edges.assign(status=[f"<span class='pill {'ok' if s == 'identical' else 'warn' if s.startswith('identical') else 'bad'}'>"
                                 f"{_esc(s)}</span>" for s in edges["status"]])
        parts.append("<section><h2>Edge cases</h2><p class='sub'>Each case calls one changed method on both "
                     "implementations with the same input: <code>detect_boundary</code> on hand-made series of 0 to 500 "
                     "points and windows of 1 to 600, <code>regime_detection</code> with extreme window lengths, steps "
                     "and filters, <code>fit_predict</code> on odd raw data, <code>predict_optimize</code>, and "
                     "<code>detect_features</code> with <code>n_jobs</code> where the smoothing window changes inside a "
                     "group. Every result must be identical, or both must raise the same exception.</p>")
        parts.append(_table(e, "edges", numeric=("n",), html_cols=("status",), filter_box=True))
        if fuzz_summary.get("count"):
            by_kind = ", ".join(f"{v['identical']}/{v['count']} {k}" for k, v in fuzz_summary["by_kind"].items())
            parts.append(f"<div class='note'>Random inputs (seed {fuzz_summary['seed']}): {fuzz_summary['count']:,} cases "
                         f"({by_kind}), "
                         f"{fuzz_summary['identical']:,} identical ({fuzz_summary['both_raise']:,} raise the same error "
                         f"in both), {fuzz_summary['different']} different.</div>")
        if ts_acc:
            parts.append(f"<div class='note'>Theil-Sen kernel against scikit-learn's TheilSenRegressor on "
                         f"{ts_acc['inputs']} random series ({ts_acc['windows']:,} windows of 10 points): largest slope "
                         f"difference {ts_acc['max_abs_slope_diff']:.2g}; {ts_acc['threshold_flips']} window means moved "
                         f"across the boundary threshold.</div>")
        parts.append("</section>")

    parts.append("<section><h2>Inputs</h2><p class='sub'>Generated groups are written to <code>inputs/</code> as CSV "
                 "folders (Time, Pressure, Derivative) with a manifest, so they can be reused.</p>")
    gi = pd.DataFrame([{"group": g["name"], "kind": g["kind"], "scenario": g["scenario"],
                        "transients": len(g["frames"]), "points": int(sum(len(f) for f in g["frames"])),
                        "description": g["description"], "expected": g["expected"], "source": g["source"]}
                       for g in groups])
    parts.append(_table(gi, "inputs", numeric=("transients", "points"), filter_box=True) + "</section>")

    env = run_info["environment"]
    parts.append("<section><h2>Run</h2>" + _table(pd.DataFrame(run_info["implementations"]), "impls") +
                 f"<footer>Python {_esc(env['python'])}, numpy {_esc(env['numpy'])}, pandas {_esc(env['pandas'])}, "
                 f"numba {_esc(env['numba'])}, scikit-learn {_esc(env['scikit-learn'])}, scikit-optimize "
                 f"{_esc(env['scikit-optimize'])}, {_esc(env['platform'])}, {env['cpu_count']} CPUs<br>"
                 f"Command: <code>{_esc(run_info['command'])}</code></footer></section></main></body></html>")
    (out / "detect_features_validation_report.html").write_text("".join(parts), encoding="utf-8")
    return out / "detect_features_validation_report.html"
