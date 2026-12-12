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

PUBLIC, REPO = "#d1495b", "#2b6cb0"
PALETTE = ["#2b6cb0", "#d1495b", "#2f9e44", "#e67700", "#7048e8", "#0c8599", "#c2255c", "#5c940d", "#495057"]
SCORES = [("pressure_stability_score", "pressure stability"), ("rate_stability_score", "rate stability"),
          ("rate_change_significance_score", "rate change significance")]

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
    hover = ("%{customdata[0]}<br>%{customdata[1]} transients, %{x:,} points<br>public %{customdata[2]:.3f} s"
             "<br>repo %{customdata[3]:.3f} s<br>speed-up x%{y:.2f}<extra></extra>")
    for i, (scen, d) in enumerate(timing.groupby(["kind", "scenario"], sort=False)):
        color = PALETTE[i % len(PALETTE)]
        f.add_trace(go.Scatter(x=d["n_points"], y=d["speedup"], mode="markers", name=" / ".join(scen),
                               marker=dict(color=color, size=10, line=dict(width=1, color="white")),
                               customdata=np.c_[d["case"], d["transients"], d["ref_s"], d["cand_s"]],
                               hovertemplate=hover))
    f.add_hline(y=1, line_dash="dash", line_color="#888")
    f.update_layout(title="Speed-up per case", height=430, xaxis_title="pressure + rate points passed to compute_scores",
                    yaxis_title="public time / repo time", xaxis_type="log", template="plotly_white",
                    margin=dict(t=50, l=60, r=20, b=50))
    return f


def _totals_figure(totals):
    lab = totals["kind"] + " / " + totals["scenario"]
    f = go.Figure()
    f.add_bar(x=lab, y=totals["ref_s"], name="public", marker_color=PUBLIC)
    f.add_bar(x=lab, y=totals["cand_s"], name="repo", marker_color=REPO)
    f.update_layout(barmode="group", title="compute_scores time by scenario (sum of cases)", height=430,
                    yaxis_title="seconds", template="plotly_white", margin=dict(t=50, l=60, r=20, b=110))
    return f


def _scores_figure(pl):
    f = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.45, 0.55],
                      subplot_titles=("pressure passed to compute_scores, transients shaded",
                                      "scores per transient (at its middle)"))
    p = pl["pressure"]
    f.add_trace(go.Scattergl(x=p.index, y=p.to_numpy(), mode="lines", line=dict(color="#495057", width=1),
                             name="pressure", showlegend=False), 1, 1)
    # transients as one filled band trace (a shape per transient is slow with hundreds of them)
    lo, hi = float(np.nanmin(p.to_numpy())), float(np.nanmax(p.to_numpy()))
    xs, ys = [], []
    for s, e in zip(pl["start"], pl["end"]):
        xs += [s, s, e, e, None]
        ys += [lo, hi, hi, lo, None]
    f.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="none", fillcolor="rgba(43,108,176,0.10)",
                           name="transients", hoverinfo="skip", showlegend=False), 1, 1)
    for i, (col, label) in enumerate(SCORES):
        color = PALETTE[[0, 2, 3][i]]
        f.add_trace(go.Scatter(x=pl["mid"], y=pl["ref"][col], mode="markers", name=f"{label}, public",
                               legendgroup=col, marker=dict(symbol="circle-open", size=11, color=color,
                                                            line=dict(width=1.6, color=color)),
                               hovertemplate=f"{label} public %{{y:.4f}}<extra></extra>"), 2, 1)
        f.add_trace(go.Scatter(x=pl["mid"], y=pl["cand"][col], mode="markers", name=f"{label}, repo",
                               legendgroup=col, marker=dict(size=4, color=color),
                               hovertemplate=f"{label} repo %{{y:.4f}}<extra></extra>"), 2, 1)
    f.update_yaxes(title_text="pressure", row=1, col=1)
    f.update_yaxes(title_text="score", row=2, col=1)
    f.update_layout(title=f"{pl['name']}: {pl['description'][:110]}", height=560, template="plotly_white",
                    legend=dict(orientation="h", y=-0.08), margin=dict(t=70, l=60, r=20, b=40))
    return f


def write(out, run_info, timing, totals, equality, scores, edge_rows, fuzz_summary, stored_rows, plots):
    passed = run_info["passed"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    edges = pd.DataFrame(edge_rows)
    n_edge_ok = int(edges["status"].str.startswith("identical").sum()) if len(edges) else 0
    ref_i, cand_i = run_info["implementations"]
    n_tr = sum(int(c["transients"]) for c in run_info["cases"])

    parts = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
             f"initial-scale=1'><title>Transient quality scores validation</title><style>{CSS}</style>"]
    if go is not None:
        parts.append(f"<script>{get_plotlyjs()}</script>")
    parts.append(f"<script>{JS}</script></head><body>")
    parts.append(f"<header><h1>Transient quality scores (compute_scores) validation <span class='pill verdict "
                 f"{'ok' if passed else 'bad'}'>{'PASS' if passed else 'FAIL'}</span></h1><p>public pta-learn "
                 f"{_esc(ref_i['version'])} ({_esc(ref_i['quality scores'])}) vs repo {_esc(cand_i['version'])} "
                 f"({_esc(cand_i['quality scores'])}) &middot; {_esc(run_info['started'])} &middot; "
                 f"{len(run_info['cases'])} cases, {n_tr:,} transients</p></header><main>")

    kp = [_kpi("Result checks", f"{n_ok}/{n_eq}", "scores, percentiles, merge=False, feature table",
               "ok" if n_ok == n_eq and n_eq else "bad")]
    if len(edges):
        kp.append(_kpi("Edge cases", f"{n_edge_ok}/{len(edges)}", "identical outcome incl. errors",
                       "ok" if n_edge_ok == len(edges) else "bad"))
    if fuzz_summary.get("count"):
        kp.append(_kpi("Random inputs", f"{fuzz_summary['identical']:,}/{fuzz_summary['count']:,}",
                       ", ".join(f"{v['count']} {k}" for k, v in fuzz_summary["by_kind"].items()),
                       "ok" if fuzz_summary["different"] == 0 else "bad"))
    timing_all, timing = timing, timing.dropna(subset=["speedup"]) if not timing.empty else timing
    if not timing.empty:
        r, c = timing["ref_s"].sum(), timing["cand_s"].sum()
        kp.append(_kpi("Overall speed-up", f"x{r / c:.2f}", f"{_duration(r)} → {_duration(c)} over all cases"))
        typ = timing[timing["kind"].isin(["dataset", "synthetic"])]
        if len(typ):
            kp.append(_kpi("Median, resampled histories", f"x{typ['speedup'].median():.2f}",
                           f"{len(typ)} datasets and synthetic histories ({_esc(run_info['args']['pressure_resample'])} pressure, "
                           f"{_esc(run_info['args']['rate_resample'])} rate bins)"))
        best = timing.loc[timing["speedup"].idxmax()]
        kp.append(_kpi("Largest speed-up", f"x{best['speedup']:.1f}",
                       f"{_esc(best['case'])}: {int(best['n_points']):,} points, {int(best['transients'])} transients"))
    parts.append(f"<div class='kpis'>{''.join(kp)}</div>")

    items = [
        "<b>Time windows by binary search:</b> for every transient, <code>extract_pressure_features</code>, "
        "<code>extract_rate_features</code> and <code>extract_stat_test_results</code> selected their data with a "
        "boolean mask over the whole series (<code>(index &gt;= start) &amp; (index &lt; end)</code>), five masks per "
        "transient. On a sorted time index that is the same as a contiguous slice, so the repo finds the two ends with "
        "<code>np.searchsorted</code> and slices. When the index is not a sorted, NaT-free nanosecond "
        "<code>DatetimeIndex</code>, or a window bound is not a plain timestamp of the same time-zone kind, the original "
        "mask runs instead.",
        "<b>Lighter Wilcoxon call:</b> <code>scipy.stats.wilcoxon</code> wraps its core in a generic axis/NaN handler "
        "that costs more than the test itself on these short arrays. For 1-D, finite, equal-length float64 inputs of "
        "more than 2 points the repo calls the same core (<code>scipy.stats._wilcoxon._wilcoxon_nd</code>) with the "
        "same arguments; everything else still goes through <code>scipy.stats.wilcoxon</code>. The shortcut is only "
        "used on scipy 1.15 (the version pta-learn pins), so another scipy falls back to the public call.",
        "<b>Exact count instead of a permutation test:</b> when a Wilcoxon test has 3 to 13 pairs and the rates "
        "have ties or equal values on both sides (steady, stepped or rounded rates, which is common in allocated "
        "rate data), scipy runs a permutation test over all 2<sup>n</sup> sign flips and recomputes the statistic "
        "for each one, about 0.25 s per test. Flipping signs does not change the ranks, so every flip's statistic is a "
        "sum of whole or half ranks; the repo counts these sums exactly and forms the p-value with the same "
        "comparisons and arithmetic as scipy. It takes well under a millisecond and gives the same p-value, "
        "including the tie and zero handling. Same scipy 1.15 condition as above.",
        "<b>Not done:</b> the audit also suggested computing the rolling mean once for the whole series. It would not "
        "give identical numbers: the per-transient rolling mean restarts at each transient "
        "(<code>min_periods=1</code> inside the slice) and pandas' running sums depend on where they start, so that "
        "idea was left out. Running all Wilcoxon tests in one batched call is not exact either (scipy decides on ties "
        "and the exact/approximate method across the whole batch).",
        "<b>Unchanged:</b> every formula, the score transforms, the rate percentiles, the order of operations and all "
        "error messages. What remains is pandas' per-slice cost (rolling mean, std, quantiles) and scipy's Wilcoxon core for larger or tie-free samples.",
    ]
    parts.append("<section><h2>What changed vs public pta-learn</h2><ul class='changes'>"
                 + "".join(f"<li>{i}</li>" for i in items) + "</ul></section>")

    if not timing.empty:
        parts.append("<section><h2>Speed</h2><p class='sub'>Each point is one case; above the dashed line the repo is "
                     "faster. Times are one <code>compute_scores(transients, rate, pressure)</code> call, after a warm-up "
                     f"call in the same process (medians of {run_info['args']['repeats']} run(s), public and repo "
                     "alternating). The gain is largest on raw (not resampled) series, because the masks it removes scan "
                     "the whole series for every transient, and on steady or rounded rates, where scipy's permutation "
                     "test was most of the time.</p>")
        if go is not None:
            parts.append(f"<div class='grid2'><div>{_fig_html(_speed_figure(timing))}</div>"
                         f"<div>{_fig_html(_totals_figure(totals))}</div></div>")
        tt = totals.rename(columns={"ref_s": "public (s)", "cand_s": "repo (s)", "speedup": "speed-up",
                                    "saved_s": "saved (s)", "n_points": "points"})
        parts.append("<h3>Totals</h3>" + _table(tt, "totals", numeric=[c for c in tt.columns if c not in ("kind", "scenario")],
                                                formats={"speed-up": "x{:.2f}"}, cell_class=_speed_class))
        ok = equality.groupby("case")["equal"].all() if len(equality) else pd.Series(dtype=bool)
        per = timing_all.assign(result=timing_all["case"].map(lambda g: "identical" if ok.get(g, False) else "DIFFERS"))
        per = per.rename(columns={"ref_s": "public (s)", "cand_s": "repo (s)", "speedup": "speed-up",
                                  "saved_s": "saved (s)", "n_points": "points",
                                  "ms_per_transient_public": "public ms/transient",
                                  "ms_per_transient_repo": "repo ms/transient"})
        per = per.drop(columns=["ref_best_s", "cand_best_s"])
        parts.append("<h3>Per case</h3><p class='sub'>Click a header to sort; type to filter.</p>" + _table(
            per, "percase", numeric=("transients", "pressure_points", "rate_points", "points", "public (s)", "repo (s)",
                                     "speed-up", "saved (s)", "public ms/transient", "repo ms/transient"),
            formats={"speed-up": "x{:.2f}", "public ms/transient": "{:.2f}", "repo ms/transient": "{:.2f}"},
            cell_class=_speed_class, filter_box=True))
        parts.append("</section>")

    if go is not None and plots:
        parts.append("<section><h2>Scores: public vs repo</h2><p class='sub'>Top: the pressure series given to "
                     "<code>compute_scores</code>, with each transient shaded. Bottom: the three scores of every "
                     "transient. Large open circles are public pta-learn, small dots this repository, so a dot centred "
                     "in a circle of the same colour is the same score. Click legend entries to hide a score.</p>")
        for pl in plots:
            parts.append(_fig_html(_scores_figure(pl)))
        parts.append("</section>")

    parts.append("<section><h2>Result checks</h2><p class='sub'>For every case, public pta-learn and the repo run on "
                 "copies of the same inputs and must give exactly the same result (values, dtypes, index and columns; "
                 "no tolerance): the scores table and rate percentiles from <code>compute_scores</code> with "
                 "<code>merge=True</code>, the scores table with <code>merge=False</code>, and the feature table from "
                 "<code>compute_features</code>. A call that raises must raise the same exception in both.</p>")
    if len(equality):
        summ = equality.groupby(["call", "check"], sort=False).agg(checks=("equal", "size"),
                                                                   identical=("equal", "sum")).reset_index()
        parts.append(_table(summ, "eqsummary", numeric=("checks", "identical")))
        fails = equality[~equality["equal"].astype(bool)]
        if len(fails):
            parts.append("<h3>Differences</h3>" + _table(fails, "fails"))
    if len(scores):
        parts.append("<h3>Scores per case</h3><p class='sub'>Mean of each public score over the case's transients, and "
                     "whether the repo's scores table is identical.</p>"
                     + _table(scores, "scores", numeric=[c for c in scores.columns if c.startswith("mean") or c in
                                                         ("transients", "NaN scores")],
                              formats={c: "{:.4f}" for c in scores.columns if c.startswith("mean")}, filter_box=True))
    if stored_rows:
        parts.append("<h3>Scores stored in the datasets</h3><p class='sub'>Informational only: the dataset's TI table "
                     "already holds scores, computed by the app with its own resampling. They are compared with public "
                     "pta-learn's scores from this run's resampling "
                     f"({_esc(run_info['args']['pressure_resample'])} pressure, {_esc(run_info['args']['rate_resample'])} "
                     "rate). A difference here says the settings differ, not that the repo is wrong.</p>"
                     + _table(pd.DataFrame(stored_rows), "stored"))
    parts.append("</section>")

    if len(edges):
        e = edges.assign(status=[f"<span class='pill {'ok' if s == 'identical' else 'warn' if s.startswith('identical') else 'bad'}'>"
                                 f"{_esc(s)}</span>" for s in edges["status"]])
        parts.append("<section><h2>Edge cases</h2><p class='sub'>Each case calls one public function of "
                     "<code>transient_quality_scores</code> on both implementations with the same input: windows at, "
                     "before and after the series, empty and one-point windows, unsorted, duplicated, tz-aware, "
                     "integer and non-time indexes, NaN, inf, huge and tiny values, other dtypes, zero, NaN and negative "
                     "durations, every Wilcoxon path (exact, permutation, normal approximation, zero differences), and "
                     "<code>compute_scores</code> on odd TI tables (empty, text timestamps, NaT, overlapping, unsorted). "
                     "Every result must be identical, or both must raise the same exception.</p>")
        parts.append(_table(e, "edges", numeric=("n",), html_cols=("status",), filter_box=True))
        if fuzz_summary.get("count"):
            by_kind = ", ".join(f"{v['identical']}/{v['count']} {k}" for k, v in fuzz_summary["by_kind"].items())
            parts.append(f"<div class='note'>Random inputs (seed {fuzz_summary['seed']}): {fuzz_summary['count']:,} cases "
                         f"({by_kind}), {fuzz_summary['identical']:,} identical ({fuzz_summary['both_raise']:,} raise "
                         f"the same error in both), {fuzz_summary['different']} different.</div>")
        parts.append("</section>")

    parts.append("<section><h2>Inputs</h2><p class='sub'>Datasets and synthetic histories are resampled before "
                 "<code>compute_scores</code> as its docstring recommends (mean of each bin; set with "
                 "<code>--pressure-resample</code> and <code>--rate-resample</code>). Stress cases start from one "
                 "one-year synthetic history. <code>--write-inputs</code> saves the synthetic histories as app datasets "
                 "under <code>inputs/</code>, so they can be fed back in.</p>")
    ci = pd.DataFrame(run_info["cases"]).rename(columns={"name": "case"})
    parts.append(_table(ci, "inputs", numeric=("transients", "pressure_points", "rate_points"), filter_box=True)
                 + "</section>")

    env = run_info["environment"]
    parts.append("<section><h2>Run</h2>" + _table(pd.DataFrame(run_info["implementations"]), "impls") +
                 f"<footer>Python {_esc(env['python'])}, numpy {_esc(env['numpy'])}, pandas {_esc(env['pandas'])}, "
                 f"scipy {_esc(env['scipy'])}, {_esc(env['platform'])}, {env['cpu_count']} CPUs<br>"
                 f"Command: <code>{_esc(run_info['command'])}</code></footer></section></main></body></html>")
    (out / "quality_scores_validation_report.html").write_text("".join(parts), encoding="utf-8")
    return out / "quality_scores_validation_report.html"
