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

PUBLIC, REPO, GREEDY = "#d1495b", "#2b6cb0", "#e67700"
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
    if col == "result":
        return "good" if v == "identical" else "poor"
    return ""


def _time_figure(timing, scaling):
    """Search time against group size, log scale: the doubling of public pta-learn shows as a straight line."""
    f = go.Figure()
    hover = "%{customdata[0]}<br>%{customdata[1]} transients<br>%{y:.4f} s<extra>%{fullData.name}</extra>"
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.15, 0.15, len(timing))
    for col, name, color, symbol in (("ref_s", "public pta-learn", PUBLIC, "circle"),
                                     ("cand_s", "repo (default, exact)", REPO, "circle"),
                                     ("greedy_s", "repo, opt-in greedy", GREEDY, "x")):
        d = timing[timing[col].notna()] if col in timing else timing.iloc[:0]
        if len(d):
            f.add_trace(go.Scatter(x=d["transients"] + jitter[:len(d)], y=d[col], mode="markers", name=name,
                                   marker=dict(color=color, symbol=symbol, size=8, opacity=0.85),
                                   customdata=np.c_[d["group"], d["transients"]], hovertemplate=hover))
    if scaling:
        s = pd.DataFrame(scaling)
        f.add_trace(go.Scatter(x=s["transients"], y=s["cand_s"], mode="markers+lines", name="repo only (no pattern)",
                               marker=dict(color=REPO, symbol="diamond-open", size=11, line=dict(width=2)),
                               line=dict(color=REPO, dash="dot"),
                               hovertemplate="%{x} transients<br>%{y:.3f} s<extra>repo only</extra>"))
        if s["greedy_s"].notna().any():
            f.add_trace(go.Scatter(x=s["transients"], y=s["greedy_s"], mode="markers+lines", name="greedy, repo only",
                                   marker=dict(color=GREEDY, symbol="x", size=9), line=dict(color=GREEDY, dash="dot"),
                                   hovertemplate="%{x} transients<br>%{y:.4f} s<extra>greedy</extra>"))
    f.update_layout(title="Search time vs transients in the group (log scale)", height=430, template="plotly_white",
                    xaxis_title="transients in the group", yaxis_title="seconds", yaxis_type="log",
                    margin=dict(t=50, l=60, r=20, b=50))
    return f


def _speed_figure(timing):
    f = go.Figure()
    hover = ("%{customdata[0]}<br>%{customdata[1]} transients<br>public %{customdata[2]:.3f} s"
             "<br>repo %{customdata[3]:.4f} s<br>speed-up x%{y:.1f}<extra></extra>")
    for i, (scen, d) in enumerate(timing.groupby("scenario", sort=False)):
        f.add_trace(go.Scatter(
            x=d["transients"] + np.random.default_rng(i).uniform(-0.2, 0.2, len(d)), y=d["speedup"], mode="markers",
            name=scen, marker=dict(color=PALETTE[i % len(PALETTE)], size=9),
            customdata=np.c_[d["group"], d["transients"], d["ref_s"], d["cand_s"]], hovertemplate=hover))
    f.add_hline(y=1, line_dash="dash", line_color="#888")
    f.update_layout(title="Speed-up per group (public time / repo time, log scale)", height=430,
                    xaxis_title="transients in the group", yaxis_title="speed-up", yaxis_type="log",
                    template="plotly_white", margin=dict(t=50, l=60, r=20, b=50))
    return f


def _pattern_figure(pl, max_transients=8):
    """Each transient's regime labels with public's and the repo's stable-pattern intervals drawn over them."""
    outs = pl["outputs"][:max_transients]
    n = len(outs)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"transient {k + 1}" for k in range(n)],
                        horizontal_spacing=0.04, vertical_spacing=0.14)
    shown = set()
    for k, o in enumerate(outs):
        r, c = k // cols + 1, k % cols + 1
        fr = o.iloc[::2]
        y = fr["Log_pressure_derivative"].to_numpy(float)
        finite = y[np.isfinite(y)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        for reg in sorted(pd.unique(fr["Regime"].dropna())):
            d = fr[fr["Regime"] == reg]
            try:
                ri = int(reg)
            except (TypeError, ValueError):
                ri = -1
            name = REGIME_NAMES[ri] if 0 <= ri < 5 else str(reg)
            fig.add_trace(go.Scatter(x=d["Log_time"], y=d["Log_pressure_derivative"], mode="markers", name=name,
                                     legendgroup=name, showlegend=name not in shown,
                                     marker=dict(size=4, color=REGIME_COLORS[ri] if 0 <= ri < 5 else "#888"),
                                     hovertemplate=f"{name}<br>log t %{{x:.3f}}<extra></extra>"), row=r, col=c)
            shown.add(name)
        for who, iv, color, dash, y0 in (("public stable pattern", pl["ref"], PUBLIC, "solid", hi + 0.08 * (hi - lo + 1e-9)),
                                         ("repo stable pattern", pl["cand"], REPO, "dot", hi + 0.16 * (hi - lo + 1e-9))):
            if iv is None:
                continue
            for col in iv.columns:
                v = iv[col].to_numpy()
                if len(v) < 2 or pd.isna(v[:2]).any():
                    continue
                x0, x1 = np.log10(float(v[0])), np.log10(float(v[1]))
                label = f"{who}: {col}"
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y0], mode="lines", name=label, legendgroup=label,
                                         showlegend=label not in shown,
                                         line=dict(color=color, width=5 if who.startswith("public") else 3, dash=dash),
                                         hovertemplate=f"{label}<br>log t %{{x:.3f}}<extra></extra>"), row=r, col=c)
                shown.add(label)
    title = f"{pl['name']}: {pl['description']}"[:150]
    fig.update_layout(title=title, height=270 * rows + 80, template="plotly_white",
                      margin=dict(t=70, l=40, r=20, b=30), legend=dict(font=dict(size=11)))
    return fig


def write(out, run_info, groups, timing, totals, equality, patterns, edge_rows, fuzz_summary, plots, scaling):
    passed = run_info["passed"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    edges = pd.DataFrame(edge_rows)
    n_edge_ok = int(edges["status"].str.startswith("identical").sum()) if len(edges) else 0
    ref_i, cand_i = run_info["implementations"]
    n_tr = sum(int(g["transients"]) for g in run_info["groups"])
    greedy = run_info.get("greedy") or {}

    parts = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
             f"initial-scale=1'><title>Pattern search validation</title><style>{CSS}</style>"]
    if go is not None:
        parts.append(f"<script>{get_plotlyjs()}</script>")
    parts.append(f"<script>{JS}</script></head><body>")
    parts.append(f"<header><h1>PatternRecognition pattern search validation <span class='pill verdict "
                 f"{'ok' if passed else 'bad'}'>{'PASS' if passed else 'FAIL'}</span></h1><p>public pta-learn "
                 f"{_esc(ref_i['version'])} ({_esc(ref_i['pattern search'])}) vs repo {_esc(cand_i['version'])} "
                 f"({_esc(cand_i['pattern search'])}) &middot; {_esc(run_info['started'])} &middot; {len(groups)} groups, "
                 f"{n_tr} transients</p></header><main>")

    kp = [_kpi("Result checks", f"{n_ok}/{n_eq}", "recognized flag, stable pattern, confidence, search log",
               "ok" if n_ok == n_eq and n_eq else "bad")]
    if len(edges):
        kp.append(_kpi("Edge cases", f"{n_edge_ok}/{len(edges)}", "identical outcome incl. errors",
                       "ok" if n_edge_ok == len(edges) else "bad"))
    if fuzz_summary.get("count"):
        kp.append(_kpi("Random inputs", f"{fuzz_summary['identical']:,}/{fuzz_summary['count']:,}",
                       ", ".join(f"{v['count']} {k}" for k, v in fuzz_summary["by_kind"].items()),
                       "ok" if fuzz_summary["different"] == 0 else "bad"))
    if not timing.empty:
        r, c = timing["ref_s"].sum(), timing["cand_s"].sum()
        kp.append(_kpi("Speed-up, all groups", f"x{r / c:.0f}", f"{_duration(r)} → {_duration(c)} of search time"))
        big = timing.sort_values("ref_s").iloc[-1]
        kp.append(_kpi(f"Slowest group ({int(big['transients'])} transients)", f"x{big['speedup']:.0f}",
                       f"{_duration(big['ref_s'])} → {_duration(big['cand_s'])}"))
    if scaling:
        last = scaling[-1]
        kp.append(_kpi(f"Repo only, {last['transients']} transients", _duration(last["cand_s"]),
                       "no shared pattern: every subset searched"))
    if greedy.get("groups"):
        kp.append(_kpi("Opt-in greedy (not default)", f"{greedy['same']}/{greedy['groups']}",
                       "groups where it finds public's result; informational", "info"))
    if run_info.get("skipped_groups"):
        kp.append(_kpi("Not compared", str(len(run_info["skipped_groups"])),
                       "groups public detect_features could not process; see Inputs", "bad"))
    parts.append(f"<div class='kpis'>{''.join(kp)}</div>")

    items = [
        "<b>Subset search:</b> <code>get_interval</code> tries every subset of transients (all of them, then each with "
        "one left out, then two, ... up to N − 2 for <code>get_stable_pattern</code>), so the work doubles with each "
        "transient. Public pta-learn builds a 500-point log grid, interpolates every kept transient and scans the runs "
        "with pandas for every subset. The repo interpolates each transient once per distinct grid (at most N² grids, "
        "set by which transient starts last and which ends first), packs the regime labels into bits, and scores a "
        "whole level of subsets with NumPy bit operations.",
        "<b>Same arithmetic where it matters:</b> the interpolation is the same <code>interp1d</code> call on the same "
        "grid, durations use the same <code>np.log10</code> values, ties keep the first longest run and the first best "
        "subset in public's order, and the printed log is the same. Subsets that cannot reach the minimum length are "
        "skipped with a safe upper bound.",
        "<b>Fallback:</b> inputs the vectorised path does not cover (non-numeric columns, non-standard regime tables, "
        "non-finite times) run public's original loop, so errors and odd cases behave the same.",
        "<b>Opt-in greedy search:</b> <code>get_interval(..., search='greedy')</code> and "
        "<code>get_stable_pattern(..., search='greedy')</code> keep only the best subset from each level and try "
        "leaving out one more transient from it (about N²/2 subsets). It is off by default and can find a different "
        "or no pattern; this report counts how often.",
        "<b>Unchanged:</b> <code>detect_features</code>, <code>compute_confidence</code>, plots and every other "
        "method. Inputs run through public pta-learn's <code>detect_features</code> once and both searches get that "
        "output.",
    ]
    parts.append("<section><h2>What changed vs public pta-learn</h2><ul class='changes'>"
                 + "".join(f"<li>{i}</li>" for i in items) + "</ul></section>")

    if not timing.empty:
        parts.append("<section><h2>Speed</h2><p class='sub'>Times are <code>get_interval</code> called as "
                     "<code>get_stable_pattern</code> calls it (minimum length 0.3, up to N − 2 transients left out), "
                     f"medians of up to {run_info['args']['repeats']} runs; groups where public pta-learn is slow are "
                     "timed fewer times. Groups with no shared pattern are the worst case: every subset is searched. "
                     "Groups larger than 14 transients are timed on the repo only.</p>")
        if go is not None:
            parts.append(f"<div class='grid2'><div>{_fig_html(_time_figure(timing, scaling))}</div>"
                         f"<div>{_fig_html(_speed_figure(timing))}</div></div>")
        tt = totals.rename(columns={"ref_s": "public (s)", "cand_s": "repo (s)", "greedy_s": "greedy (s)",
                                    "speedup": "speed-up", "saved_s": "saved (s)"})
        parts.append("<h3>Totals by scenario</h3>" + _table(
            tt, "totals", numeric=[c for c in tt.columns if c not in ("kind", "scenario")],
            formats={"speed-up": "x{:,.1f}", "repo (s)": "{:,.4f}", "greedy (s)": "{:,.4f}"}, cell_class=_speed_class))
        ok = equality.groupby("group")["equal"].all() if len(equality) else pd.Series(dtype=bool)
        per = timing.assign(result=timing["group"].map(lambda g: "identical" if ok.get(g, False) else "DIFFERS"))
        per["greedy_same"] = per["greedy_same"].map({True: "same", False: "differs"}).fillna("")
        per = per.rename(columns={"ref_s": "public (s)", "cand_s": "repo (s)", "speedup": "speed-up",
                                  "saved_s": "saved (s)", "gsp_ref_s": "get_stable_pattern public (s)",
                                  "gsp_cand_s": "get_stable_pattern repo (s)", "greedy_s": "greedy (s)",
                                  "greedy_same": "greedy vs public"})
        parts.append("<h3>Per group</h3><p class='sub'>Click a header to sort; type to filter. "
                     "<code>get_stable_pattern</code> columns include its plots.</p>" + _table(
            per, "pergroup", numeric=("transients", "public (s)", "repo (s)", "speed-up", "saved (s)",
                                      "get_stable_pattern public (s)", "get_stable_pattern repo (s)", "greedy (s)",
                                      "repeats"),
            formats={"speed-up": "x{:,.1f}", "repo (s)": "{:,.4f}", "greedy (s)": "{:,.4f}"},
            cell_class=_speed_class, filter_box=True))
        if scaling:
            parts.append("<h3>Repo only: larger groups</h3><p class='sub'>Detection-level groups with no shared pattern "
                         "(every subset is searched). Public pta-learn is not run: its time doubles with each "
                         "transient.</p>" + _table(pd.DataFrame(scaling), "scaling",
                                                   numeric=("transients", "cand_s", "greedy_s"),
                                                   formats={"greedy_s": "{:,.4f}"}))
        parts.append("</section>")

    if go is not None and plots:
        parts.append("<section><h2>Stable patterns: public vs repo</h2><p class='sub'>Dots: the regime labels "
                     "<code>detect_features</code> gave each transient (pta-learn's colours). Bars above the data: the "
                     "stable-pattern interval each implementation found (thick red: public, dotted blue: repo); they "
                     "should lie on top of each other. Up to 8 transients are drawn per group.</p>")
        for pl in plots:
            parts.append(_fig_html(_pattern_figure(pl)))
        parts.append("</section>")

    parts.append("<section><h2>Result checks</h2><p class='sub'>For every group, public pta-learn and the repo run "
                 "<code>get_stable_pattern</code> (minimum length 0.3) and <code>get_interval</code> at the other "
                 f"minimum lengths ({', '.join(f'{m:g}' for m in run_info['args']['min_lengths'])}) on the same "
                 "<code>detect_features</code> output. Compared: <code>pattern_recognized</code>, "
                 "<code>stable_pattern_intervals</code> (values, dtypes, index, columns), <code>confidence</code>, "
                 "and the printed search log without its timing line. Exact equality, no tolerance; an error must be "
                 "the same error in both.</p>")
    if len(equality):
        summ = equality.groupby(["kind", "check"], sort=False).agg(
            checks=("equal", "size"), identical=("equal", "sum")).reset_index()
        parts.append(_table(summ, "eqsummary", numeric=("checks", "identical")))
        fails = equality[~equality["equal"].astype(bool)]
        if len(fails):
            parts.append("<h3>Differences</h3>" + _table(fails, "fails"))
    if len(patterns):
        pt = patterns.copy()
        for col in ("same in repo", "greedy same"):
            pt[col] = pt[col].map({True: "yes", False: "NO"}).fillna("")
        parts.append("<h3>Stable pattern per group</h3><p class='sub'>What public pta-learn found (log₁₀ time range "
                     "and confidence per regime), how many transients it left out, and whether the repo matches. "
                     "The greedy columns are the opt-in search, informational.</p>"
                     + _table(pt, "patterns", numeric=("transients",), filter_box=True))
    parts.append("</section>")

    if len(edges):
        e = edges.assign(status=[f"<span class='pill {'ok' if s == 'identical' else 'warn' if s.startswith('identical') else 'bad'}'>"
                                 f"{_esc(s)}</span>" for s in edges["status"]])
        parts.append("<section><h2>Edge cases</h2><p class='sub'>Each case calls <code>get_interval</code> or "
                     "<code>get_stable_pattern</code> on both implementations with the same hand-made input: 0 to 16 "
                     "transients, minimum lengths at and next to an exact run length, missing or extra columns, "
                     "unsorted, duplicate, NaN, zero and negative times, odd dtypes, unknown or missing labels, ties, "
                     "and state left from an earlier call. Every result must be identical, or both must raise the same "
                     "exception.</p>")
        parts.append(_table(e, "edges", numeric=("n",), html_cols=("status",), filter_box=True))
        if fuzz_summary.get("count"):
            by_kind = ", ".join(f"{v['identical']}/{v['count']} {k}" for k, v in fuzz_summary["by_kind"].items())
            parts.append(f"<div class='note'>Random inputs (seed {fuzz_summary['seed']}): {fuzz_summary['count']:,} cases "
                         f"({by_kind}), {fuzz_summary['identical']:,} identical ({fuzz_summary['both_raise']:,} raise the "
                         f"same error in both), {fuzz_summary['different']} different.</div>")
        parts.append("</section>")

    parts.append("<section><h2>Inputs</h2><p class='sub'>Raw groups run through public pta-learn's "
                 "<code>detect_features</code> first (cached on disk). Generated groups are written to "
                 "<code>inputs/</code> as CSV folders with a manifest, so they can be reused: raw transients "
                 "(Time, Pressure, Derivative), or <code>detect_features</code> output with a Regime column for the "
                 "detection-level groups.</p>")
    gi = pd.DataFrame([{"group": g["name"], "kind": g["kind"], "scenario": g["scenario"], "transients": g["transients"],
                        "description": g["description"], "expected": g["expected"], "source": g["source"]}
                       for g in groups])
    parts.append(_table(gi, "inputs", numeric=("transients",), filter_box=True))
    if run_info.get("skipped_groups"):
        parts.append("<h3>Not compared</h3><p class='sub'>Public pta-learn's <code>detect_features</code> failed on "
                     "these groups, so neither search ran on them.</p>" + _table(pd.DataFrame(run_info["skipped_groups"]), "skipped"))
    parts.append("</section>")

    env = run_info["environment"]
    parts.append("<section><h2>Run</h2>" + _table(pd.DataFrame(run_info["implementations"]), "impls") +
                 f"<footer>Python {_esc(env['python'])}, numpy {_esc(env['numpy'])}, pandas {_esc(env['pandas'])}, "
                 f"scipy {_esc(env['scipy'])}, {_esc(env['platform'])}, {env['cpu_count']} CPUs<br>"
                 f"Command: <code>{_esc(run_info['command'])}</code></footer></section></main></body></html>")
    (out / "pattern_search_validation_report.html").write_text("".join(parts), encoding="utf-8")
    return out / "pattern_search_validation_report.html"
