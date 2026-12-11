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
SCENARIO_COLORS = {}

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


def _scenario_color(name):
    if name not in SCENARIO_COLORS:
        SCENARIO_COLORS[name] = PALETTE[len(SCENARIO_COLORS) % len(PALETTE)]
    return SCENARIO_COLORS[name]


def _speed_figures(timing):
    t = timing.copy()
    t["der_speedup"] = t["der_ref_median_s"] / t["der_cand_median_s"]
    t["pipe_speedup"] = t["pipeline_ref_median_s"] / t["pipeline_cand_median_s"]
    t["group"] = np.where(t["dataset"].str.contains("__synthetic_"), "synthetic datasets", t["scenario"])
    hover = ("%{customdata[0]}<br>%{customdata[1]} #%{customdata[2]} (%{customdata[3]})<br>points %{x:,}"
             "<br>public %{customdata[4]:.3f} ms<br>repo %{customdata[5]:.3f} ms<br>speed-up x%{y:.2f}<extra></extra>")
    f1 = go.Figure()
    for g, d in t.groupby("group", sort=False):
        for metric, symbol, label in (("der", "circle", "der"), ("pipe", "circle-open", "cal_loglog")):
            pref = "der" if metric == "der" else "pipeline"
            f1.add_trace(go.Scatter(
                x=d["n_points"], y=d[f"{metric}_speedup"], mode="markers", name=f"{g} - {label}",
                marker=dict(symbol=symbol, size=9, color=_scenario_color(g), line=dict(width=1.5)),
                customdata=np.column_stack([d["dataset"], d["scenario"], d["transient"], d["type"],
                                            d[f"{pref}_ref_median_s"] * 1e3, d[f"{pref}_cand_median_s"] * 1e3]),
                hovertemplate=hover))
    f1.add_hline(y=1, line_dash="dash", line_color="#888", annotation_text="no change", annotation_position="bottom right")
    f1.update_layout(template="plotly_white", height=430, margin=dict(l=60, r=20, t=40, b=50),
                     title="Speed-up per transient (filled: der, open: full cal_loglog)",
                     xaxis=dict(type="log", title="points in transient"),
                     yaxis=dict(type="log", title="speed-up (public time / repo time)"),
                     legend=dict(font=dict(size=11)))

    f2 = go.Figure()
    for impl, col, color in (("public pta-learn", "der_ref_median_s", PUBLIC), ("repo (vectorized)", "der_cand_median_s", REPO)):
        f2.add_trace(go.Scatter(x=t["n_points"], y=t[col] * 1e3, mode="markers", name=impl,
                                marker=dict(color=color, size=8, opacity=.8),
                                customdata=np.column_stack([t["dataset"], t["scenario"], t["transient"]]),
                                hovertemplate="%{customdata[0]} %{customdata[1]} #%{customdata[2]}<br>points %{x:,}"
                                              "<br>%{y:.3f} ms<extra>" + impl + "</extra>"))
        ok = (t["n_points"] > 0) & (t[col] > 0)
        if ok.sum() >= 2:
            k, b = np.polyfit(np.log10(t.loc[ok, "n_points"]), np.log10(t.loc[ok, col] * 1e3), 1)
            xs = np.geomspace(t.loc[ok, "n_points"].min(), t.loc[ok, "n_points"].max(), 50)
            f2.add_trace(go.Scatter(x=xs, y=10 ** (b + k * np.log10(xs)), mode="lines", showlegend=False,
                                    line=dict(color=color, dash="dot", width=1.5), hoverinfo="skip"))
    f2.update_layout(template="plotly_white", height=430, margin=dict(l=60, r=20, t=40, b=50),
                     title="der time vs transient size", xaxis=dict(type="log", title="points in transient"),
                     yaxis=dict(type="log", title="time per call (ms)"))
    return f1, f2


def _totals_figure(totals):
    labels = [f"{d}<br>{s}" for d, s in zip(totals["dataset"].str.replace("__synthetic_", " synth: "), totals["scenario"])]
    f = go.Figure()
    f.add_trace(go.Bar(x=labels, y=totals["der_ref_s"] * 1e3, name="public pta-learn", marker_color=PUBLIC))
    f.add_trace(go.Bar(x=labels, y=totals["der_cand_s"] * 1e3, name="repo (vectorized)", marker_color=REPO,
                       text=[f"x{v:.1f}" for v in totals["der_speedup"]], textposition="outside"))
    f.update_layout(template="plotly_white", barmode="group", height=420, margin=dict(l=60, r=20, t=40, b=110),
                    title="Total der time per dataset and scenario (labels: speed-up)",
                    yaxis=dict(type="log", title="sum of median times (ms)"))
    return f


def _overlay_traces(fig, transients, row=None, col=None, show_legend=True, max_points=3000):
    """Public derivative as open circles, repo derivative as a line, pressure change as dotted line."""
    for i, tr in enumerate(transients):
        ref, cand = tr["ref"], tr["cand"]
        if ref is None or cand is None or len(ref) == 0:
            continue
        color = PALETTE[i % len(PALETTE)]
        step = max(1, len(ref) // max_points)
        r, c = ref.iloc[::step], cand.iloc[::step]
        name = f"#{tr['key']} {tr['type']}"
        diff = float(np.nanmax(np.abs(ref["Derivative"].to_numpy(float) - cand["Derivative"].to_numpy(float)))) \
            if len(ref) == len(cand) else float("nan")
        kw = dict(row=row, col=col) if row else {}
        fig.add_trace(go.Scatter(x=r["Delta_Time"], y=r["Delta_Pressure"], mode="lines", legendgroup=name,
                                 showlegend=False, line=dict(color=color, dash="dot", width=1), opacity=.6,
                                 hovertemplate=f"{name} Δp<br>Δt %{{x:.4g}} h<br>Δp %{{y:.4g}}<extra></extra>"), **kw)
        fig.add_trace(go.Scatter(x=r["Delta_Time"], y=r["Derivative"], mode="markers", name=f"{name} public",
                                 legendgroup=name, showlegend=show_legend,
                                 marker=dict(symbol="circle-open", size=8, color=color, line=dict(width=1.5)),
                                 hovertemplate=f"{name} public<br>Δt %{{x:.4g}} h<br>derivative %{{y:.6g}}<extra></extra>"), **kw)
        fig.add_trace(go.Scatter(x=c["Delta_Time"], y=c["Derivative"], mode="lines", name=f"{name} repo",
                                 legendgroup=name, showlegend=show_legend, line=dict(color=color, width=1.6),
                                 hovertemplate=f"{name} repo<br>Δt %{{x:.4g}} h<br>derivative %{{y:.6g}}"
                                               f"<br>max |repo-public| {diff:.3g}<extra></extra>"), **kw)


def _overlay_figure(title, transients):
    f = go.Figure()
    _overlay_traces(f, transients)
    f.update_layout(template="plotly_white", height=520, margin=dict(l=60, r=20, t=50, b=50), title=title,
                    xaxis=dict(type="log", title="Δt (h)"), yaxis=dict(type="log", title="Δp, derivative (pressure unit)"),
                    legend=dict(font=dict(size=11), groupclick="togglegroup"))
    return f


def _synthetic_grid(entries):
    cols = 4
    rows = int(np.ceil(len(entries) / cols))
    f = make_subplots(rows=rows, cols=cols, subplot_titles=[f"{e['model']}<br><sub>{e['shape']}</sub>" for e in entries],
                      horizontal_spacing=.05, vertical_spacing=.12)
    for k, e in enumerate(entries):
        r, c = k // cols + 1, k % cols + 1
        _overlay_traces(f, e["transients"], row=r, col=c, show_legend=False, max_points=1500)
        f.update_xaxes(type="log", row=r, col=c)
        f.update_yaxes(type="log", row=r, col=c)
    f.update_layout(template="plotly_white", height=360 * rows + 60, margin=dict(l=40, r=20, t=110, b=30),
                    title=dict(text="Synthetic responses: public (open circles) vs repo (lines), dotted = Δp", y=.995))
    f.update_annotations(font_size=12)
    return f


def write(out, run_info, datasets_info, timing, equality, totals, edge_named, fuzz_summary, plot_data):
    passed = run_info["passed"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    n_bit = int(equality["bit_identical"].fillna(False).astype(bool).sum()) if len(equality) else 0
    edges = pd.DataFrame(edge_named)
    n_edge_ok = int(edges["status"].str.startswith("identical").sum()) if len(edges) else 0
    real = [d for d in datasets_info if d["kind"] == "real"]
    synth = [d for d in datasets_info if d["kind"] == "synthetic"]

    parts = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Bourdet derivative validation</title><style>{CSS}</style>"]
    if go is not None:
        parts.append(f"<script>{get_plotlyjs()}</script>")
    parts.append(f"<script>{JS}</script></head><body>")
    ref_i, cand_i = run_info["implementations"]
    parts.append(f"<header><h1>Bourdet derivative validation <span class='pill verdict {'ok' if passed else 'bad'}'>"
                 f"{'PASS' if passed else 'FAIL'}</span></h1><p>public pta-learn {_esc(ref_i['version'])} "
                 f"({_esc(ref_i['der_kind'])} der) vs repo {_esc(cand_i['version'])} ({_esc(cand_i['der_kind'])} der)"
                 f" &middot; {_esc(run_info['started'])} &middot; {len(real)} dataset(s), {len(synth)} synthetic</p></header><main>")

    # KPI tiles
    kp = [_kpi("Result checks", f"{n_ok}/{n_eq}", f"{n_bit} bit-identical", "ok" if n_ok == n_eq else "bad")]
    if len(edges):
        kp.append(_kpi("Edge cases", f"{n_edge_ok}/{len(edges)}", "identical outcome incl. errors",
                       "ok" if n_edge_ok == len(edges) else "bad"))
    if fuzz_summary.get("count"):
        kp.append(_kpi("Random inputs", f"{fuzz_summary['identical']:,}/{fuzz_summary['count']:,}",
                       f"{fuzz_summary['vectorized_path']:,} vectorized, "
                       f"{fuzz_summary['loop_short'] + fuzz_summary['loop_fallback']:,} via the loop",
                       "ok" if fuzz_summary["different"] == 0 else "bad"))
    if not totals.empty:
        best = totals.loc[totals["der_speedup"].idxmax()]
        kp.append(_kpi("Best der speed-up", f"x{best['der_speedup']:.1f}",
                       f"{_esc(best['dataset'])} / {_esc(best['scenario'])}, {int(best['n_points']):,} points"))
        kp.append(_kpi("der time saved", _duration(totals['der_saved_s'].sum()),
                       f"{_duration(totals['der_ref_s'].sum())} → {_duration(totals['der_cand_s'].sum())} over all runs"))
        kp.append(_kpi("Points processed", f"{int(timing['n_points'].sum()):,}", f"{len(timing)} timed transients"))
    parts.append(f"<div class='kpis'>{''.join(kp)}</div>")

    # short summary of what changed
    items = []
    if not timing.empty:
        vec = timing[timing["path"] == "vectorized"]
        big = vec[vec["n_points"] >= 1000]
        speed = (f"x{(big['der_ref_median_s'] / big['der_cand_median_s']).median():.0f} median on transients of "
                 f"1,000+ points (max x{(big['der_ref_median_s'] / big['der_cand_median_s']).max():.0f})"
                 if len(big) else f"x{(vec['der_ref_median_s'] / vec['der_cand_median_s']).median():.1f} median"
                 if len(vec) else "no vectorized transients in this run")
        items.append(f"<b>Faster:</b> <code>der</code> finds every point's neighbours with one vectorized binary search "
                     f"instead of a Python loop; {speed}. The full <code>cal_loglog</code> call gains less because "
                     "transient selection and superposition time are unchanged.")
    items.append(f"<b>Same results:</b> {n_ok}/{n_eq} result checks"
                 + (f", {n_edge_ok}/{len(edges)} edge cases" if len(edges) else "")
                 + (f" and {fuzz_summary['identical']:,}/{fuzz_summary['count']:,} random inputs" if fuzz_summary.get("count") else "")
                 + f" are identical to public pta-learn {_esc(ref_i['version'])} (values, NaN positions, dtypes, raised errors).")
    items.append("<b>No slower case:</b> inputs under 24 points, unsorted or NaN times and non-float64 columns run the "
                 "original loop, so short transients keep their old speed and unusual inputs keep their old behaviour.")
    parts.append("<section><h2>What changed vs public pta-learn</h2><ul class='changes'>"
                 + "".join(f"<li>{i}</li>" for i in items) + "</ul></section>")

    # speed
    if not timing.empty:
        parts.append("<section><h2>Speed-up</h2><p class='sub'>Each point is one transient. Above the dashed line the "
                     "repo is faster. <code>der</code> is the changed function; <code>cal_loglog</code> includes "
                     "transient selection and superposition time, which are unchanged.</p>")
        if go is not None:
            f1, f2 = _speed_figures(timing)
            parts.append(f"<div class='grid2'><div>{_fig_html(f1)}</div><div>{_fig_html(f2)}</div></div>")
            parts.append(_fig_html(_totals_figure(totals)))
        tt = totals.assign(**{"der public (ms)": totals["der_ref_s"] * 1e3, "der repo (ms)": totals["der_cand_s"] * 1e3,
                              "der saved (ms)": totals["der_saved_s"] * 1e3, "der speed-up": totals["der_speedup"],
                              "cal_loglog speed-up": totals["pipeline_speedup"]})
        parts.append("<h3>Totals</h3>" + _table(
            tt[["dataset", "scenario", "transients", "n_points", "der public (ms)", "der repo (ms)", "der saved (ms)",
                "der speed-up", "cal_loglog speed-up"]], "totals",
            numeric=("transients", "n_points", "der public (ms)", "der repo (ms)", "der saved (ms)", "der speed-up",
                     "cal_loglog speed-up"), formats={"der speed-up": "x{:.2f}", "cal_loglog speed-up": "x{:.2f}"},
            cell_class=_speed_class))
        eqk = equality[equality["check"] == "cal_loglog output"][["dataset", "scenario", "transient", "detail"]]
        per = timing.merge(eqk, on=["dataset", "scenario", "transient"], how="left")
        per = per.assign(**{"der public (ms)": per["der_ref_median_s"] * 1e3, "der repo (ms)": per["der_cand_median_s"] * 1e3,
                            "saved (ms)": (per["der_ref_median_s"] - per["der_cand_median_s"]) * 1e3,
                            "der speed-up": per["der_ref_median_s"] / per["der_cand_median_s"],
                            "cal_loglog speed-up": per["pipeline_ref_median_s"] / per["pipeline_cand_median_s"],
                            "result": per["detail"]})
        parts.append("<h3>Per transient</h3><p class='sub'>Click a header to sort; type to filter. Green: at least 10% "
                     "faster, grey: within 10%, red: slower. The path column shows which branch of <code>der</code> ran.</p>" + _table(
            per[["dataset", "scenario", "transient", "type", "n_points", "rows_out", "path", "der public (ms)",
                 "der repo (ms)", "saved (ms)", "der speed-up", "cal_loglog speed-up", "result"]], "pertransient",
            numeric=("n_points", "rows_out", "der public (ms)", "der repo (ms)", "saved (ms)", "der speed-up",
                     "cal_loglog speed-up"), formats={"der speed-up": "x{:.2f}", "cal_loglog speed-up": "x{:.2f}"},
            cell_class=_speed_class, filter_box=True))
        parts.append("</section>")

    # derivative overlays
    if go is not None and plot_data:
        parts.append("<section><h2>Derivatives: public vs repo</h2><p class='sub'>Open circles: public pta-learn. "
                     "Lines: this repository. Dotted: pressure change. Hover a line for the largest difference. "
                     "Click legend entries to hide transients.</p>")
        for d in real:
            if d["name"] in plot_data:
                parts.append(_fig_html(_overlay_figure(f"{d['name']} (original data)", plot_data[d["name"]]["transients"])))
        entries = [plot_data[d["name"]] for d in synth if d["name"] in plot_data]
        if entries:
            parts.append(_fig_html(_synthetic_grid(entries)))
        parts.append("</section>")

    # equality
    fails = equality[~equality["equal"].astype(bool)] if len(equality) else equality
    parts.append(f"<section><h2>Result checks</h2><p class='sub'>Public and repo outputs compared for every transient "
                 f"(whole frame incl. superposition time), over an L sweep, for densified data and for the written "
                 f"app files. Tolerance rtol={run_info['args']['rtol']}, atol={run_info['args']['atol']}.</p>")
    summ = equality.groupby(["dataset", "check"], sort=False).agg(
        checks=("equal", "size"), passed=("equal", "sum"),
        bit_identical=("bit_identical", lambda s: int(s.fillna(False).astype(bool).sum()))).reset_index()
    parts.append(_table(summ, "eqsummary", numeric=("checks", "passed", "bit_identical")))
    if len(fails):
        parts.append("<h3>Failures</h3>" + _table(fails[["dataset", "scenario", "check", "transient", "L", "detail"]], "fails"))
    parts.append("</section>")

    # edge cases
    if len(edges):
        e = edges.assign(status=[f"<span class='pill {'ok' if s == 'identical' else 'warn' if s.startswith('identical') else 'bad'}'>"
                                 f"{_esc(s)}</span>" for s in edges["status"]])
        e = e[["case", "description", "n", "L", "path", "status", "detail"]]
        parts.append("<section><h2>Edge cases</h2><p class='sub'>Each case runs both implementations and requires the "
                     "same frame (values, NaN positions, dtypes, index) or the same exception. The path column shows "
                     "which branch of the repo's <code>der</code> ran: <b>vectorized</b>, <b>loop (short input)</b> "
                     "for fewer than 24 points, or <b>loop fallback</b> for unsorted/NaN times and non-float64 "
                     "columns.</p>")
        parts.append(_table(e, "edges", numeric=("n", "L"), html_cols=("status",)))
        if fuzz_summary.get("count"):
            parts.append(f"<div class='note'>Random inputs (seed {fuzz_summary['seed']}): {fuzz_summary['count']:,} cases, "
                         f"{fuzz_summary['identical']:,} identical ({fuzz_summary['both_raise']:,} of them raise the same "
                         f"error in both), {fuzz_summary['different']} different. Paths: "
                         f"{fuzz_summary['vectorized_path']:,} vectorized, {fuzz_summary['loop_short']:,} short-input "
                         f"loop, {fuzz_summary['loop_fallback']:,} loop fallback.</div>")
        parts.append("</section>")

    # datasets
    parts.append("<section><h2>Datasets</h2><p class='sub'>Inputs, notes, written outputs, and the recomputed loglogs "
                 "compared with the loglogs stored in each dataset.</p>")
    for d in datasets_info:
        kind = "<span class='pill mute'>synthetic</span>" if d["kind"] == "synthetic" else "<span class='pill ok'>real</span>"
        stored_flags = [v for e in d["stored"] for k, v in e.items() if " vs " in k]
        n_diff = sum(str(v).startswith("differs") for v in stored_flags)
        badge = (f"<span class='pill warn'>{n_diff} stored loglog value set(s) differ</span>" if n_diff
                 else "<span class='pill ok'>stored loglogs reproduced</span>" if stored_flags else "")
        parts.append(f"<details{' open' if d['kind'] == 'real' else ''}><summary>{_esc(d['name'])} {kind} {badge}</summary>"
                     "<div class='note'>")
        parts.append(f"Path <code>{_esc(d['aw'])}</code><br>Pressure: {_esc(d['pressure_source'])}, "
                     f"{d['n_pressure_points']:,} points over {d['time_span_hr']:.1f} h; TI transients computed "
                     f"{d['computed']} of {d['ti_rows']}")
        if d.get("model_description"):
            parts.append(f"<br>Model: {_esc(d['model_description'])}; expected derivative: {_esc(d['shape'])}"
                         f"<br>Based on the {_esc(d.get('fit', ''))}")
        for n in d["notes"]:
            parts.append(f"<br>Note: {_esc(n)}")
        for p in d.get("outputs", []):
            parts.append(f"<br>Output: <code>{_esc(p)}</code>")
        parts.append("</div>")
        if d["stored"]:
            parts.append(_table(pd.DataFrame(d["stored"]).fillna(""), f"stored_{abs(hash(d['name']))}"))
        parts.append("</details>")
    parts.append("</section>")

    env = run_info["environment"]
    parts.append("<section><h2>Run</h2>" + _table(pd.DataFrame(run_info["implementations"]), "impls") +
                 f"<footer>Python {_esc(env['python'])}, numpy {_esc(env['numpy'])}, pandas {_esc(env['pandas'])}, "
                 f"{_esc(env['platform'])}, {env['cpu_count']} CPUs<br>Command: <code>{_esc(run_info['command'])}</code>"
                 "</footer></section></main></body></html>")
    (out / "report.html").write_text("".join(parts), encoding="utf-8")
    return out / "report.html"


def plot_payload(outputs):
    """Per-transient public/repo frames from run_scenario outputs (original scenario)."""
    return [{"key": o["t"]["key"], "type": o["t"]["row"]["status"],
             "ref": o["ref"][0], "cand": o["cand"][0]} for o in outputs]

