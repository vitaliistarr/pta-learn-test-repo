"""Self-contained HTML report (plotly.js embedded, works offline) for run_validation.py (import and plotting)."""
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


def _import_figure(import_raw, imports):
    r = pd.DataFrame(import_raw)
    f = go.Figure()
    for who, color in (("public", PUBLIC), ("repo", REPO)):
        d = r[r["implementation"] == who]
        f.add_trace(go.Box(x=d["import_s"] * 1e3, name=who, marker_color=color, boxpoints="all", jitter=0.4,
                           pointpos=0, orientation="h", hovertemplate="%{x:.0f} ms<extra></extra>"))
    f.update_layout(title=f"import pta_learn in a fresh Python process ({len(r) // 2} runs each)", height=260,
                    xaxis_title="milliseconds", template="plotly_white", showlegend=False,
                    margin=dict(t=50, l=60, r=20, b=50), xaxis=dict(rangemode="tozero"))
    return f


def _first_use_figure(first_use):
    c = pd.DataFrame(first_use)
    f = go.Figure()
    for who, color in (("public", PUBLIC), ("repo", REPO)):
        d = c[c["implementation"] == who]
        f.add_bar(y=d["entry point"], x=d["import_s"], name=f"{who}: import", orientation="h",
                  marker_color=color, opacity=0.45, offsetgroup=who)
        f.add_bar(y=d["entry point"], x=d["first_call_s"], base=d["import_s"], name=f"{who}: first call",
                  orientation="h", marker_color=color, offsetgroup=who)
    f.update_layout(barmode="group", height=330, title="New Python session: import + first call",
                    xaxis_title="seconds", template="plotly_white", margin=dict(t=50, l=10, r=20, b=50),
                    yaxis=dict(autorange="reversed"))
    return f


def _memory_figure(batch_rows, batch):
    f = make_subplots(rows=1, cols=2, subplot_titles=("Figures held by pyplot", "Process memory (RSS)"),
                      horizontal_spacing=0.1)
    n_plots = batch[0]["plots"]
    for who, color in (("public", PUBLIC), ("repo", REPO)):
        d = batch_rows[batch_rows["implementation"] == who].copy()
        # one x axis: plots 0..N, then PatternRecognition runs after them
        d["x"] = np.where(d["phase"] == "plots", d["iteration"], n_plots + d["iteration"] * max(1, n_plots // 20))
        text = np.where(d["phase"] == "plots", "after " + d["iteration"].astype(str) + " plots",
                        "after " + d["iteration"].astype(str) + " PatternRecognition runs")
        f.add_trace(go.Scatter(x=d["x"], y=d["pyplot_figures"], name=who, mode="lines+markers", line=dict(color=color),
                               marker=dict(size=4), text=text, hovertemplate="%{text}: %{y} figures<extra></extra>"),
                    row=1, col=1)
        f.add_trace(go.Scatter(x=d["x"], y=d["rss_mb"], name=who, mode="lines+markers", line=dict(color=color),
                               marker=dict(size=4), text=text, showlegend=False,
                               hovertemplate="%{text}: %{y:.0f} MB<extra></extra>"), row=1, col=2)
    for col in (1, 2):
        f.add_vline(x=n_plots, line_dash="dot", line_color="#888", row=1, col=col)
        f.update_xaxes(title_text=f"PTAClassifier.plot calls, then PatternRecognition runs (right of the line)",
                       row=1, col=col)
    f.update_yaxes(title_text="figures", row=1, col=1)
    f.update_yaxes(title_text="MB", row=1, col=2)
    f.update_layout(height=400, template="plotly_white", margin=dict(t=50, l=60, r=20, b=60))
    return f


def _totals_figure(totals):
    lab = totals["workflow"].str.split(" ").str[0] + ": " + totals["kind"] + " / " + totals["scenario"]
    f = go.Figure()
    f.add_bar(x=lab, y=totals["ref_s"], name="public", marker_color=PUBLIC)
    f.add_bar(x=lab, y=totals["cand_s"], name="repo", marker_color=REPO)
    f.update_layout(barmode="group", title="Workflow time in a warm process (sum per scenario)", height=380,
                    yaxis_title="seconds", template="plotly_white", margin=dict(t=50, l=60, r=20, b=110))
    return f


def _status_pill(s):
    kind = "ok" if s == "identical" else "warn" if s.startswith("identical") or s in (INTENDED, "skipped") else "bad"
    return f"<span class='pill {kind}'>{_esc(s)}</span>"


INTENDED = "differs as intended"


def write(out, run_info, groups, histories, imports, import_raw, first_use, batch, batch_rows, timing, totals,
          equality, edge_rows, fuzz_summary, examples):
    passed = run_info["passed"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    edges = pd.DataFrame(edge_rows)
    n_edge_ok = int(edges["status"].str.startswith("identical").sum()) if len(edges) else 0
    n_intended = int((edges["status"] == INTENDED).sum()) if len(edges) else 0
    ref_i, cand_i = run_info["implementations"]

    parts = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
             f"initial-scale=1'><title>import and plotting validation</title><style>{CSS}</style>"]
    if go is not None:
        parts.append(f"<script>{get_plotlyjs()}</script>")
    parts.append(f"<script>{JS}</script></head><body>")
    parts.append(f"<header><h1>Import time and plotting validation <span class='pill verdict "
                 f"{'ok' if passed else 'bad'}'>{'PASS' if passed else 'FAIL'}</span></h1><p>public pta-learn "
                 f"{_esc(ref_i['version'])} ({_esc(ref_i['imports'])}) vs repo {_esc(cand_i['version'])} "
                 f"({_esc(cand_i['imports'])}) &middot; {_esc(run_info['started'])} &middot; {len(groups)} transient "
                 f"groups, {len(histories)} pressure/rate histories</p></header><main>")

    kp = []
    if imports:
        a, b = imports
        kp.append(_kpi("import pta_learn", f"{a['import_s'] * 1e3:.0f} → {b['import_s'] * 1e3:.0f} ms",
                       f"x{a['import_s'] / b['import_s']:.2f}, median of {b['runs']} fresh processes",
                       "ok" if b["heavy modules loaded"] == "none" else "bad"))
        if not (pd.isna(a["rss_after_import_mb"]) or pd.isna(b["rss_after_import_mb"])):
            kp.append(_kpi("Memory after import", f"{a['rss_after_import_mb']:.0f} → {b['rss_after_import_mb']:.0f} MB",
                           "process memory (RSS) right after import pta_learn"))
    if batch:
        a, b = batch
        kp.append(_kpi("Figures left in pyplot", f"{a['pyplot_figures_after_plots']} → {b['pyplot_figures_after_plots']}",
                       f"after {a['plots']} PTAClassifier.plot calls (Agg)",
                       "ok" if b["pyplot_figures_after_plots"] <= 1 else "bad"))
        kp.append(_kpi("Memory growth", f"{a['rss_growth_plots_mb']:.0f} → {b['rss_growth_plots_mb']:.0f} MB",
                       f"same {a['plots']} plots; {a['runs']} PatternRecognition runs: "
                       f"{a['rss_growth_runs_mb']:.0f} → {b['rss_growth_runs_mb']:.0f} MB"))
        kp.append(_kpi("Time per plot in a batch", f"{a['plot_time_ms']:.0f} → {b['plot_time_ms']:.0f} ms",
                       "PTAClassifier.plot; pyplot slows down as open figures pile up",
                       "ok" if b["plot_time_ms"] <= a["plot_time_ms"] * 1.1 else "bad"))
    kp.append(_kpi("Result checks", f"{n_ok}/{n_eq}", "numbers, frames, figures (artists + pixels)",
                   "ok" if n_ok == n_eq and n_eq else "bad"))
    if len(edges):
        kp.append(_kpi("Edge cases", f"{n_edge_ok + n_intended}/{len(edges)}",
                       f"{n_edge_ok} identical, {n_intended} intended difference",
                       "ok" if run_info["checks"]["edge cases"] else "bad"))
    if fuzz_summary.get("count"):
        kp.append(_kpi("Random inputs", f"{fuzz_summary['identical']:,}/{fuzz_summary['count']:,}",
                       ", ".join(f"{v['count']} {k}" for k, v in fuzz_summary["by_kind"].items()),
                       "ok" if fuzz_summary["different"] == 0 else "bad"))
    parts.append(f"<div class='kpis'>{''.join(kp)}</div>")

    loaded = imports[0]["heavy modules loaded"] if imports else "scikit-learn, scikit-optimize, matplotlib, plotly, ..."
    items = [
        f"<b>Deferred imports:</b> public pta-learn loads {_esc(loaded)} as soon as <code>import pta_learn</code> runs. "
        "The repo binds those names to small placeholders (<code>pta_learn/_lazy.py</code>) that import the library "
        "on first use and then put the real object back into the module, so code that uses the names sees the same "
        "classes and functions. numba, numpy, pandas and scipy's base package still load at import.",
        "<b>Figure release:</b> <code>PTAClassifier.plot</code> and <code>PatternRecognition.get_stable_pattern</code> "
        "return a new matplotlib figure each call, and pyplot kept every one of them open, so memory grew in batch runs. "
        "Under a non-interactive backend (Agg, pdf, svg, ...: scripts and batch jobs) the repo now closes its previous "
        "figure in pyplot when it draws the next one. The returned figure objects are unchanged, can still be saved, "
        "and the newest one stays current for <code>plt.savefig()</code>.",
        "<b>Unchanged:</b> notebooks and GUI backends keep every figure, as before; all public names, arguments, "
        "return values and figure content; the numeric code paths (so warm workflow times are the same).",
        f"<b>Intended difference:</b> under a non-interactive backend, pyplot no longer lists older pta-learn figures, "
        "so <code>plt.get_fignums()</code> is shorter and <code>plt.close()</code> on the newest figure does not bring "
        "an older pta-learn figure back as the current one. The edge cases show this case separately.",
    ]
    parts.append("<section><h2>What changed vs public pta-learn</h2><ul class='changes'>"
                 + "".join(f"<li>{i}</li>" for i in items) + "</ul></section>")

    if imports:
        parts.append("<section><h2>Speed: import time</h2><p class='sub'>Each run is a new Python interpreter that only runs "
                     "<code>import pta_learn</code>, alternating public and repo, after two untimed runs each "
                     "(bytecode and caches ready). Bottom: what the import loads.</p>")
        if go is not None and import_raw:
            parts.append(_fig_html(_import_figure(import_raw, imports)))
        it = pd.DataFrame(imports).drop(columns=["who"]).rename(columns={
            "import_s": "median (s)", "p10_s": "p10 (s)", "p90_s": "p90 (s)", "min_s": "fastest (s)",
            "rss_after_import_mb": "memory after import (MB)"})
        parts.append(_table(it, "imports", numeric=("runs", "median (s)", "p10 (s)", "p90 (s)", "fastest (s)",
                                                    "memory after import (MB)")))
        if first_use:
            parts.append("<h3>Time to first result</h3><p class='sub'>A new interpreter imports pta-learn and makes "
                         "the first call of each entry point on the repository's data. Deferred libraries load inside "
                         "the first call instead, so this shows what a new session saves overall. <code>ti_workflow</code> still "
                         "loads matplotlib and scikit-learn on its first call, because <code>TPMR</code> uses kneebow, "
                         "which imports them.</p>")
            if go is not None:
                parts.append(_fig_html(_first_use_figure(first_use)))
            parts.append(_table(pd.DataFrame(first_use), "firstuse", numeric=("runs", "import_s", "first_call_s", "total_s")))
        parts.append("</section>")

    if batch:
        parts.append(f"<section><h2>Speed: memory in a batch run</h2><p class='sub'>One fresh process per implementation with "
                     f"the Agg backend: {batch[0]['plots']} <code>PTAClassifier.plot</code> calls on the reference "
                     f"transients, then {batch[0]['runs']} full PatternRecognition runs (detect_features + "
                     "get_stable_pattern), with no <code>plt.close</code> by the caller.</p>")
        if go is not None and len(batch_rows):
            parts.append(_fig_html(_memory_figure(batch_rows, batch)))
        bt = pd.DataFrame(batch).drop(columns=["who"])
        parts.append(_table(bt, "batch", numeric=[c for c in bt.columns if c != "implementation"]) + "</section>")

    parts.append("<section><h2>Result checks</h2><p class='sub'>Public pta-learn and the repo run the same calls on "
                 "the same inputs in one process. PatternRecognition: output and distance frames, parameters, every "
                 "figure (artists, data, colours, labels and rendered pixels), the stable pattern and its figure, the "
                 "plotly correlation plot. Pressure/rate histories: ti_workflow, TPMR and compute_scores outputs, and "
                 "the ti_misc plots. Exact equality, no tolerance.</p>")
    if len(equality):
        summ = equality.groupby(["workflow", "check"], sort=False).agg(
            checks=("equal", "size"), identical=("equal", "sum")).reset_index()
        parts.append(_table(summ, "eqsummary", numeric=("checks", "identical")))
        fails = equality[~equality["equal"].astype(bool)]
        if len(fails):
            parts.append("<h3>Differences</h3>" + _table(fails, "fails"))
    if examples:
        parts.append("<h3>Figures side by side</h3><p class='sub'>The stable-pattern figure of a few groups, drawn by "
                     "each implementation.</p>")
        for ex in examples:
            parts.append(f"<details open><summary>{_esc(ex['name'])}: {_esc(ex['description'][:120])} "
                         f"<span class='pill {'ok' if ex['same'] else 'bad'}'>"
                         f"{'identical' if ex['same'] else 'DIFFERS'}</span></summary><div class='grid2'>"
                         f"<div><b>public</b><br><img style='max-width:100%' src='data:image/png;base64,{ex['ref']}'></div>"
                         f"<div><b>repo</b><br><img style='max-width:100%' src='data:image/png;base64,{ex['cand']}'></div>"
                         "</div></details>")
    parts.append("</section>")

    if not timing.empty:
        parts.append("<section><h2>Speed: workflow time (warm process)</h2><p class='sub'>The numeric code did not change, so "
                     "these should match within noise; this guards against the placeholders slowing anything down. "
                     f"Median of {run_info['args']['repeats']} run(s) after a warm-up call.</p>")
        if go is not None:
            parts.append(_fig_html(_totals_figure(totals)))
        tt = totals.rename(columns={"ref_s": "public (s)", "cand_s": "repo (s)", "speedup": "speed-up",
                                    "saved_s": "saved (s)"})
        parts.append(_table(tt, "totals", numeric=[c for c in tt.columns if c not in ("workflow", "kind", "scenario")],
                            formats={"speed-up": "x{:.2f}"}, cell_class=_speed_class))
        ok = equality.groupby("input")["equal"].all() if len(equality) else pd.Series(dtype=bool)
        per = timing.assign(result=timing["input"].map(lambda g: "identical" if ok.get(g, False) else "DIFFERS"))
        per = per.drop(columns=["ref_best_s", "cand_best_s"]).rename(columns={
            "ref_s": "public (s)", "cand_s": "repo (s)", "speedup": "speed-up", "saved_s": "saved (s)"})
        parts.append("<h3>Per input</h3>" + _table(per, "perinput", numeric=("n_points", "public (s)", "repo (s)",
                                                                             "speed-up", "saved (s)"),
                                                   formats={"speed-up": "x{:.2f}"}, cell_class=_speed_class,
                                                   filter_box=True) + "</section>")

    if len(edges):
        e = edges.assign(status=[_status_pill(s) for s in edges["status"]])
        parts.append("<section><h2>Edge cases</h2><p class='sub'>Public names of every module and what the deferred "
                     "names resolve to; plots with odd inputs, sizes and flags; PatternRecognition on tiny and empty "
                     "groups; what a user reaches through pyplot after mixed sequences of pta-learn plots, own figures, "
                     "<code>savefig</code>, <code>title</code> and <code>close</code>; other backends (pdf, svg, ps, an "
                     "interactive one); released figures saved and pickled; and fresh processes (threads hitting a "
                     "deferred import together, backend switched after import, no backend set). Each must be "
                     "identical, or both must raise the same error. Rows marked <i>differs as intended</i> show the one "
                     "behaviour that changed on purpose.</p>")
        parts.append(_table(e, "edges", numeric=("n",), html_cols=("status",), filter_box=True))
        if fuzz_summary.get("count"):
            by_kind = ", ".join(f"{v['identical']}/{v['count']} {k}" for k, v in fuzz_summary["by_kind"].items())
            parts.append(f"<div class='note'>Random inputs (seed {fuzz_summary['seed']}): {fuzz_summary['count']:,} cases "
                         f"({by_kind}): classifier plots on random transients (NaN, duplicates, unsorted, scaled, "
                         "negative) and random sequences of pyplot operations; "
                         f"{fuzz_summary['identical']:,} identical ({fuzz_summary['both_raise']:,} raise the same error "
                         f"in both), {fuzz_summary['different']} different.</div>")
        parts.append("</section>")

    parts.append("<section><h2>Inputs</h2><p class='sub'>Generated inputs are written to <code>inputs/</code>: "
                 "transient groups as CSV folders (Time, Pressure, Derivative), histories as <code>_aw/WELL_BHP.pkl</code> "
                 "and <code>WELL_RATE.pkl</code>, so they can be passed back in.</p>")
    gi = pd.DataFrame([{"input": g["name"], "type": "transient group", "kind": g["kind"], "scenario": g["scenario"],
                        "size": f"{len(g['frames'])} transients", "points": int(sum(len(f) for f in g["frames"])),
                        "description": g["description"], "source": g["source"]} for g in groups]
                      + [{"input": h["name"], "type": "pressure/rate history", "kind": h["kind"], "scenario": h["scenario"],
                          "size": f"{h['points']:,} samples", "points": int(h["points"]), "description": h["description"],
                          "source": h["source"]} for h in histories])
    parts.append(_table(gi, "inputs", numeric=("points",), filter_box=True) + "</section>")

    env = run_info["environment"]
    parts.append("<section><h2>Run</h2>" + _table(pd.DataFrame(run_info["implementations"]), "impls") +
                 f"<footer>Python {_esc(env['python'])}, numpy {_esc(env['numpy'])}, pandas {_esc(env['pandas'])}, "
                 f"matplotlib {_esc(env['matplotlib'])}, scikit-learn {_esc(env['scikit-learn'])}, scikit-optimize "
                 f"{_esc(env['scikit-optimize'])}, {_esc(env['platform'])}, {env['cpu_count']} CPUs<br>"
                 f"Command: <code>{_esc(run_info['command'])}</code></footer></section></main></body></html>")
    (out / "import_plots_validation_report.html").write_text("".join(parts), encoding="utf-8")
    return out / "import_plots_validation_report.html"
