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
SMALL_SHIFT = 0.1
STATE_NOTE = ("A transient whose own search took the gp path can still differ when an earlier search in the group took "
              "another path: pta-learn's classifier switches its smoothing window from 25 to 5 points when an evaluated "
              "filter leaves 30 to 99 points, and keeps it for the rest of the group (public behaviour, unchanged). "
              "The same can make a flat-path transient differ: public's extra GP evaluations can trip that switch.")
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


def _result_class(col, v, _row):
    if col == "result" and isinstance(v, str):
        return "good" if v == "identical" else "poor" if v.startswith(("different", "error only with")) else "even"
    return ""


RESULT_COLORS = {"identical": "#2f9e44", "same labels, other values": "#8ce99a",
                 "same regimes, boundaries within": "#ffd43b", "same regimes, boundaries moved": "#f08c00",
                 "different regimes": "#d1495b", "error only with fast_search": "#5f0f40",
                 "error in both": "#adb5bd", "error only in public": "#74c0fc"}


def _rcolor(cat):
    return next((c for k, c in RESULT_COLORS.items() if cat.startswith(k)), "#888")


def _speed_figure(timing):
    f = go.Figure()
    hover = ("%{customdata[0]}<br>%{customdata[1]} transients<br>public %{customdata[2]:.2f} s"
             "<br>fast_search %{customdata[3]:.2f} s<br>speed-up x%{y:.2f}<extra></extra>")
    for i, (scen, d) in enumerate(timing.groupby("scenario", sort=False)):
        color = PALETTE[i % len(PALETTE)]
        f.add_trace(go.Scatter(
            x=d["transients"] + np.random.default_rng(i).uniform(-0.25, 0.25, len(d)), y=d["speedup_fast"],
            mode="markers", name=scen, marker=dict(color=color, size=9),
            customdata=np.c_[d["group"], d["transients"], d["ref_s"], d["fast_s"]], hovertemplate=hover))
    f.add_hline(y=1, line_dash="dash", line_color="#888")
    f.update_layout(title="detect_features speed-up with fast_search, per group", height=430,
                    xaxis_title="transients in the group", yaxis_title="public time / fast_search time",
                    template="plotly_white", margin=dict(t=50, l=60, r=20, b=50))
    return f


def _totals_figure(totals):
    lab = totals["kind"] + " / " + totals["scenario"]
    f = go.Figure()
    f.add_bar(x=lab, y=totals["ref_s"], name="public", marker_color=PUBLIC)
    f.add_bar(x=lab, y=totals["cand_s"], name="repo default", marker_color="#868e96")
    f.add_bar(x=lab, y=totals["fast_s"], name="repo fast_search", marker_color=REPO)
    f.update_layout(barmode="group", title="detect_features time by scenario (sum of groups)", height=430,
                    yaxis_title="seconds", template="plotly_white", margin=dict(t=50, l=60, r=20, b=90))
    return f


def _agreement_figure(tr):
    d = tr.assign(scen=tr["kind"] + " / " + tr["scenario"])
    tab = d.groupby(["scen", "result"], sort=False).size().unstack(fill_value=0)
    f = go.Figure()
    for cat in tab.columns:
        f.add_bar(y=tab.index, x=tab[cat], name=cat, orientation="h", marker_color=_rcolor(cat))
    f.update_layout(barmode="stack", title="fast_search vs public, per transient", height=120 + 32 * len(tab),
                    xaxis_title="transients", template="plotly_white", margin=dict(t=50, l=10, r=20, b=50),
                    legend=dict(orientation="h", y=-0.25))
    return f


def _diff_figure(diff):
    f = go.Figure()
    for cat, d in diff.groupby("result", sort=False):
        f.add_trace(go.Scatter(
            x=d["labels differ %"], y=d["max boundary shift (log t)"].fillna(-0.05), mode="markers", name=cat,
            marker=dict(color=_rcolor(cat), size=10, line=dict(width=1, color="#333")),
            customdata=np.c_[d["group"], d["transient"], d["search path"], d["filter change"]],
            hovertemplate="%{customdata[0]} #%{customdata[1]}<br>path %{customdata[2]}<br>%{x:.1f}% of points "
                          "relabelled<br>boundary move %{y:.2f} log<br>filter change %{customdata[3]:+.2f}<extra></extra>"))
    f.update_layout(title="Transients that differ: how much", height=400, template="plotly_white",
                    xaxis_title="% of points with another regime label",
                    yaxis_title="largest boundary move (log t); -0.05 = regime sequence differs",
                    margin=dict(t=50, l=60, r=20, b=50))
    return f


def _path_figure(tr):
    ok = tr[tr["search path"].notna()]
    g = ok.groupby("search path").agg(n=("transient", "size"), public=("public search s", "mean"),
                                      fast=("fast search s", "mean")).reset_index()
    f = go.Figure()
    f.add_bar(x=g["search path"] + " (" + g["n"].astype(str) + ")", y=g["public"], name="public", marker_color=PUBLIC)
    f.add_bar(x=g["search path"] + " (" + g["n"].astype(str) + ")", y=g["fast"], name="fast_search",
              marker_color=REPO)
    f.update_layout(barmode="group", title="Parameter search time per transient, by fast_search path", height=400,
                    yaxis_title="seconds (mean)", template="plotly_white", margin=dict(t=50, l=60, r=20, b=50))
    return f


def _detection_figure(pl, max_transients=8):
    ref, cand = pl["ref"][:max_transients], pl["cand"][:max_transients]
    n = len(ref)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=pl["titles"][:n],
                        horizontal_spacing=0.04, vertical_spacing=0.12)
    shown = set()
    for k, (a, b) in enumerate(zip(ref, cand)):
        r, c = k // cols + 1, k % cols + 1
        for frame, who, size, symbol in ((a, "public", 9, "circle-open"), (b, "fast_search", 4, "circle")):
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


def write(out, run_info, groups, timing, totals, equality, transients, agree, edge_rows, fuzz_summary, plots):
    passed = run_info["passed"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    edges = pd.DataFrame(edge_rows)
    n_edge_ok = int((edges["status"] == "ok").sum()) if len(edges) else 0
    ref_i, cand_i = run_info["implementations"]
    n_tr = sum(int(g["transients"]) for g in run_info["groups"])

    parts = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
             f"initial-scale=1'><title>Hyper-parameter search validation</title><style>{CSS}</style>"]
    if go is not None:
        parts.append(f"<script>{get_plotlyjs()}</script>")
    parts.append(f"<script>{JS}</script></head><body>")
    parts.append(f"<header><h1>Hyper-parameter search (fast_search) validation <span class='pill verdict "
                 f"{'ok' if passed else 'bad'}'>{'PASS' if passed else 'FAIL'}</span></h1><p>public pta-learn "
                 f"{_esc(ref_i['version'])} vs repo {_esc(cand_i['version'])} ({_esc(cand_i['search'])}) &middot; "
                 f"{_esc(run_info['started'])} &middot; {len(groups)} groups, {n_tr} transients</p></header><main>")

    kp = [_kpi("Default = public", f"{n_ok}/{n_eq}", "repo without fast_search: outputs, distances, parameters, "
               "stable pattern identical", "ok" if n_ok == n_eq and n_eq else "bad")]
    if agree:
        pct = 100 * agree["identical"] / max(agree["transients"], 1)
        kp.append(_kpi("fast_search identical", f"{pct:.1f}%", f"{agree['identical']}/{agree['transients']} transients "
                       "give exactly public's result", "info"))
        if agree.get("differ"):
            kp.append(_kpi("Where it differs", f"{agree['mean labels differ % (differing)']:.1f}%",
                           f"of points relabelled on average (max {agree['max labels differ %']:.1f}%); largest "
                           f"boundary move {agree['max boundary shift (log t)']:.2f} log; "
                           f"{agree['different regime sequences']} with another regime sequence", "info"))
        kp.append(_kpi("New errors", f"{agree['errors only with fast_search']}",
                       f"transient groups where only fast_search raised; {agree['errors only in public']} raised only "
                       "in public", "ok" if agree["errors only with fast_search"] == 0 else "bad"))
    if len(edges):
        kp.append(_kpi("Edge cases", f"{n_edge_ok}/{len(edges)}", "as required (see the list)",
                       "ok" if n_edge_ok == len(edges) else "bad"))
    if fuzz_summary.get("count"):
        kp.append(_kpi("Random surfaces", f"{fuzz_summary['ok']}/{fuzz_summary['count']}",
                       f"{fuzz_summary['flat_starts']} flat starts", "ok" if fuzz_summary["ok"] == fuzz_summary["count"]
                       else "bad"))
    if not timing.empty:
        r, f = timing["ref_s"].sum(), timing["fast_s"].sum()
        rs, fs = timing["ref_search_s"].sum(), timing["fast_search_s"].sum()
        kp.append(_kpi("detect_features speed-up", f"x{r / f:.2f}", f"{_duration(r)} → {_duration(f)} over all groups"))
        kp.append(_kpi("Search speed-up", f"x{rs / fs:.2f}", f"parameter search alone: {_duration(rs)} → {_duration(fs)}"))
    parts.append(f"<div class='kpis'>{''.join(kp)}</div>")

    paths = agree.get("identical by path", {}) if agree else {}
    items = [
        "<b>Where the time goes:</b> <code>bayesian_optimization</code> calls <code>skopt.gp_minimize</code> with 15 "
        "random points and 5 Gaussian-process steps (30 and 20 with <code>deep_search</code>). One objective call takes a "
        "few milliseconds; one Gaussian-process step (model fit plus acquisition optimisation) tens of milliseconds, "
        "so the GP steps are most of the search time.",
        "<b>The plateau:</b> when a transient's random points are all fragmented, every one scores the flat 0.1 penalty. "
        "The Gaussian process then fits a constant and its next points only explore.",
        "<b>New option <code>fast_search=True</code></b> (on <code>detect_features</code>, <code>predict_optimize</code>, "
        "<code>bayesian_optimization</code>): the same random points are evaluated first. If they are not all equal, "
        "the search is <code>gp_minimize</code>'s own, step for step, minus the model fit it makes after its last "
        "evaluation for a point it never evaluates, so the result is public's. If they are all equal, the remaining calls go to cheap space-filling points instead of GP steps; "
        "if one of them scores differently, the calls left go back to the Gaussian process, otherwise the result "
        "is the first random point, which is what <code>gp_minimize</code> returns on a flat run."
        + (" Identical to public by path: " + ", ".join(f"{k} {v}" for k, v in paths.items()) + "." if paths else ""),
        "<b>Default unchanged:</b> without <code>fast_search</code> the search is the public one, checked exactly "
        "below. A penalty with a slope and narrower bounds were tried in the audit's list but not used: both change the "
        "search for every transient, not only the flat ones.",
    ]
    parts.append("<section><h2>What changed vs public pta-learn</h2><ul class='changes'>"
                 + "".join(f"<li>{i}</li>" for i in items) + "</ul></section>")

    if not timing.empty:
        parts.append("<section><h2>Speed</h2><p class='sub'>Times are <code>detect_features</code> per group after a "
                     f"warm-up call in the same process (medians of {run_info['args']['repeats']} run(s)); search time is "
                     "the time inside <code>predict_optimize</code>, summed over the group's transients.</p>")
        if go is not None:
            parts.append(f"<div class='grid2'><div>{_fig_html(_speed_figure(timing))}</div>"
                         f"<div>{_fig_html(_totals_figure(totals))}</div></div>")
            if "search path" in transients:
                parts.append(_fig_html(_path_figure(transients)))
        tt = totals.rename(columns={"ref_s": "public (s)", "cand_s": "repo default (s)", "fast_s": "fast_search (s)",
                                    "ref_search_s": "public search (s)", "fast_search_s": "fast search (s)",
                                    "speedup_fast": "speed-up", "speedup_search": "search speed-up", "saved_s": "saved (s)"})
        parts.append("<h3>Totals</h3>" + _table(tt, "totals", numeric=[c for c in tt.columns if c not in ("kind", "scenario")],
                                                formats={"speed-up": "x{:.2f}", "search speed-up": "x{:.2f}"},
                                                cell_class=_speed_class))
        per = timing.rename(columns={"ref_s": "public (s)", "cand_s": "repo default (s)", "fast_s": "fast_search (s)",
                                     "ref_search_s": "public search (s)", "fast_search_s": "fast search (s)",
                                     "speedup_default": "speed-up default", "speedup_fast": "speed-up",
                                     "speedup_search": "search speed-up", "saved_s": "saved (s)"})
        parts.append("<h3>Per group</h3><p class='sub'>Click a header to sort; type to filter.</p>" + _table(
            per, "pergroup", numeric=[c for c in per.columns if c not in ("group", "kind", "scenario",
                                                                          "stable pattern same with fast_search")],
            formats={"speed-up": "x{:.2f}", "search speed-up": "x{:.2f}", "speed-up default": "x{:.2f}"},
            cell_class=_speed_class, filter_box=True))
        parts.append("</section>")

    if len(transients) and agree:
        parts.append("<section><h2>Does fast_search keep the results?</h2><p class='sub'>Every transient's "
                     "<code>fast_search=True</code> result against public pta-learn. <b>identical</b>: output, distances "
                     "and parameters exactly equal. Otherwise the share of points with another regime label, whether the "
                     "regimes come in the same order, and how far the boundaries between them moved in log time "
                     f"(within {SMALL_SHIFT} log counts as small). The objective columns are the value each search reached "
                     "(lower is better by pta-learn's own measure). " + STATE_NOTE + "</p>")
        if go is not None:
            diff = transients[(transients["result"] != "identical") & transients.get("labels differ %", pd.Series(dtype=float)).notna()] \
                if "labels differ %" in transients else transients.iloc[0:0]
            parts.append(f"<div class='grid2'><div>{_fig_html(_agreement_figure(transients))}</div><div>"
                         + (_fig_html(_diff_figure(diff)) if len(diff) else "<div class='note'>No transient differs.</div>")
                         + "</div></div>")
        cols = [c for c in ("group", "transient", "result", "search path", "labels differ %", "same regime sequence",
                            "max boundary shift (log t)", "filter change", "window change", "public objective",
                            "fast objective", "public regimes", "fast regimes", "public error", "fast_search error")
                if c in transients.columns]
        d = transients[transients["result"] != "identical"][cols]
        parts.append(f"<h3>Transients that differ ({len(d)})</h3>" + (_table(
            d, "differ", numeric=("transient", "labels differ %", "max boundary shift (log t)", "filter change",
                                  "window change", "public objective", "fast objective"),
            formats={"labels differ %": "{:.1f}", "max boundary shift (log t)": "{:.3f}", "filter change": "{:+.2f}",
                     "window change": "{:+.2f}", "public objective": "{:.4f}", "fast objective": "{:.4f}"},
            cell_class=_result_class, filter_box=True) if len(d) else "<div class='note'>None.</div>"))
        parts.append("<details><summary>All transients</summary>" + _table(
            transients[cols], "alltr", numeric=("transient", "labels differ %", "max boundary shift (log t)",
                                                "filter change", "window change", "public objective", "fast objective"),
            formats={"labels differ %": "{:.1f}", "max boundary shift (log t)": "{:.3f}", "filter change": "{:+.2f}",
                     "window change": "{:+.2f}", "public objective": "{:.4f}", "fast objective": "{:.4f}"},
            cell_class=_result_class, filter_box=True) + "</details></section>")

    if go is not None and plots:
        parts.append("<section><h2>Detected flow regimes: public vs fast_search</h2><p class='sub'>Transients where "
                     "fast_search differs (and the repository's reference groups). Large open circles: public pta-learn. "
                     "Small dots: fast_search. Colours are pta-learn's regime colours, so a dot inside a circle of the same "
                     "colour means the same regime. Every second point is drawn.</p>")
        for pl in plots:
            parts.append(_fig_html(_detection_figure(pl)))
        parts.append("</section>")

    parts.append("<section><h2>Result checks</h2><p class='sub'>For every group, public pta-learn's "
                 "<code>detect_features</code> is compared with the repo's default (no <code>fast_search</code>): each "
                 "output frame and distance frame (values, dtypes, index, columns), each optimized parameter set, and the "
                 "stable-pattern result for groups of up to "
                 f"{run_info['args']['stable_pattern_max']} transients. Exact equality, no tolerance.</p>")
    if len(equality):
        summ = equality.groupby(["comparison", "check"], sort=False).agg(
            checks=("equal", "size"), identical=("equal", "sum")).reset_index()
        parts.append(_table(summ, "eqsummary", numeric=("checks", "identical")))
        fails = equality[~equality["equal"].astype(bool)]
        if len(fails):
            parts.append("<h3>Differences</h3>" + _table(fails, "fails"))
    parts.append("</section>")

    if len(edges):
        e = edges.assign(status=[f"<span class='pill {'ok' if s == 'ok' else 'bad'}'>{_esc(s)}</span>"
                                 for s in edges["status"]])
        parts.append("<section><h2>Edge cases</h2><p class='sub'>The new search code against "
                     "<code>gp_minimize</code> (same random points; identical result whenever the start is not flat; "
                     "the first random point on flat surfaces; call budget kept; same errors), and PTAClassifier on odd "
                     "transients: default identical to public, <code>fast_search</code> never raising an error public "
                     "does not.</p>")
        parts.append(_table(e, "edges", numeric=("n",), html_cols=("status",), filter_box=True))
        if fuzz_summary.get("count"):
            parts.append(f"<div class='note'>Random objective surfaces (seed {fuzz_summary['seed']}): "
                         f"{fuzz_summary['count']} cases on random bounds and budgets, smooth or a flat penalty with a hole "
                         f"of 0 to 40% of the box; {fuzz_summary['ok']} as required. {fuzz_summary['flat_starts']} started "
                         f"flat: there public's GP steps found a lower value than fast_search in "
                         f"{fuzz_summary['gp_found_fast_missed']}, fast_search a lower value than public in "
                         f"{fuzz_summary['fast_found_gp_missed']}.</div>")
        parts.append("</section>")

    parts.append("<section><h2>Inputs</h2><p class='sub'>Generated groups are written to <code>inputs/</code> as CSV "
                 "folders (Time, Pressure, Derivative) with a manifest, so they can be reused.</p>")
    gi = pd.DataFrame([{"group": g["name"], "kind": g["kind"], "scenario": g["scenario"],
                        "transients": len(g["frames"]), "points": int(sum(len(f) for f in g["frames"])),
                        "deep_search": g["deep_search"], "description": g["description"], "source": g["source"]}
                       for g in groups])
    parts.append(_table(gi, "inputs", numeric=("transients", "points"), filter_box=True) + "</section>")

    env = run_info["environment"]
    parts.append("<section><h2>Run</h2>" + _table(pd.DataFrame(run_info["implementations"]), "impls") +
                 f"<footer>Python {_esc(env['python'])}, numpy {_esc(env['numpy'])}, pandas {_esc(env['pandas'])}, "
                 f"numba {_esc(env['numba'])}, scikit-learn {_esc(env['scikit-learn'])}, scikit-optimize "
                 f"{_esc(env['scikit-optimize'])}, {_esc(env['platform'])}, {env['cpu_count']} CPUs<br>"
                 f"Command: <code>{_esc(run_info['command'])}</code></footer></section></main></body></html>")
    (out / "hyperparam_search_validation_report.html").write_text("".join(parts), encoding="utf-8")
    return out / "hyperparam_search_validation_report.html"
