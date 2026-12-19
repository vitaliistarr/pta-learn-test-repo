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

REPORT_NAME = "reliability_validation_report.html"
OLD, NEW, TRUE, RATE = "#d1495b", "#2b6cb0", "#2f9e44", "#adb5bd"
REGIME_COLORS = {"Radial": "#2f9e44", "Linear-up": "#862e2e", "Linear-down": "#e67700", "Boundary": "#1c3d7a",
                 "WBS": "#4dabf7"}

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#5f6b7a;--line:#e3e7ec;--ok:#2f9e44;--okbg:#e6f6ea;
--bad:#c92a2a;--badbg:#fdecec;--warn:#b35c00;--warnbg:#fff4e0;--accent:#2b6cb0;--accbg:#e7f0fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{background:#18202e;color:#fff;padding:28px 32px}header h1{margin:0 0 4px;font-size:24px}
header p{margin:0;color:#b8c2d0}main{max-width:1240px;margin:0 auto;padding:24px 20px 60px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px 22px;margin:18px 0}
h2{margin:0 0 6px;font-size:19px}h3{margin:18px 0 6px;font-size:15px}.sub{color:var(--muted);margin:0 0 12px}
.verdictbox{border-radius:10px;padding:18px 22px;margin:18px 0;border:1px solid var(--line);background:var(--card)}
.verdictbox.ok{border-left:6px solid var(--ok)}.verdictbox.bad{border-left:6px solid var(--bad)}
.verdictbox .big{font-size:20px;font-weight:650;margin-bottom:6px}.verdictbox ul{margin:6px 0 0 18px;padding:0}
.verdictbox li{margin:4px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:24px;font-weight:650;margin-top:2px}.kpi .l{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.kpi .d{color:var(--muted);font-size:12px}.kpi.ok{border-left:4px solid var(--ok)}.kpi.bad{border-left:4px solid var(--bad)}
.kpi.info{border-left:4px solid var(--accent)}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-weight:600;font-size:12px;white-space:nowrap}
.pill.ok{background:var(--okbg);color:var(--ok)}.pill.bad{background:var(--badbg);color:var(--bad)}
.pill.warn{background:var(--warnbg);color:var(--warn)}.pill.mute{background:#eef1f4;color:var(--muted)}
.pill.chg{background:var(--accbg);color:var(--accent)}
.verdict{font-size:15px;padding:4px 14px;margin-left:10px;vertical-align:middle}
.cols3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}@media(max-width:900px){.cols3{grid-template-columns:1fr}}
.box{border:1px solid var(--line);border-radius:8px;padding:12px 14px;background:#fbfcfd}.box h4{margin:0 0 6px;font-size:13px;
text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}.box p{margin:4px 0}.box ul{margin:4px 0 0 16px;padding:0}
.box li{margin:3px 0}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}
th{background:#f1f3f6;position:sticky;top:0;cursor:pointer;user-select:none;white-space:nowrap}th:hover{background:#e6eaf0}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}.tablewrap{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:8px}
tr:hover td{background:#f8fafc}input.filter{padding:6px 10px;border:1px solid var(--line);border-radius:6px;width:280px;margin:4px 0 10px}
.good{color:var(--ok);font-weight:600}.poor{color:var(--bad);font-weight:600}.even{color:var(--muted)}
.note{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:10px 12px;color:var(--muted);margin:8px 0}
code{background:#eef1f4;padding:1px 5px;border-radius:4px;font-size:12px}
details{border:1px solid var(--line);border-radius:8px;margin:8px 0;padding:0 12px}details[open]{padding-bottom:10px}
summary{cursor:pointer;padding:9px 0;font-weight:600}.legend span{margin-right:14px}footer{color:var(--muted);font-size:12px;margin-top:20px}
nav.toc{display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 0}nav.toc a{color:#cfe0f5;text-decoration:none;font-size:13px}
nav.toc a:hover{text-decoration:underline}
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

OUTCOME_PILL = {"same": ("ok", "same as before"), "intended change": ("chg", "fixed as intended"),
                "unexpected": ("bad", "unexpected"), "note": ("warn", "known limit"), "skipped": ("mute", "skipped")}


def _esc(x):
    return html.escape(str(x))


def plotly_version():
    if go is None:
        return "not installed"
    import plotly
    return plotly.__version__


def _fig_html(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displaylogo": False, "responsive": True, "toImageButtonOptions": {"scale": 2}})


def _pill(outcome):
    cls, text = OUTCOME_PILL.get(outcome, ("mute", outcome))
    return f"<span class='pill {cls}'>{_esc(text)}</span>"


def _table(df, table_id, numeric=(), formats=None, html_cols=(), filter_box=False):
    formats = formats or {}
    head = "".join(f'<th class="{"num" if c in numeric else ""}" onclick="sortTable(this)">{_esc(c)}</th>'
                   for c in df.columns)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            cls = "num" if c in numeric else ""
            data_v = ""
            if isinstance(v, (bool, np.bool_)):
                text = "yes" if v else "no"
            elif isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
                data_v = f' data-v="{float(v)}"'
                text = formats.get(c, "{:,.2f}" if isinstance(v, (float, np.floating)) else "{:,}").format(v)
            else:
                text = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
            content = text if c in html_cols else _esc(text)
            cells.append(f'<td class="{cls}"{data_v}>{content}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    box = (f'<input class="filter" placeholder="Filter rows..." oninput="filterTable(this,\'{table_id}\')">'
           if filter_box else "")
    return (f'{box}<div class="tablewrap"><table id="{table_id}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _kpi(label, value, detail="", kind="info"):
    return (f'<div class="kpi {kind}"><div class="l">{_esc(label)}</div><div class="v">{value}</div>'
            f'<div class="d">{detail}</div></div>')


def _boxes(wrong, changed, notice):
    def block(title, items):
        return f"<div class='box'><h4>{title}</h4><ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul></div>"
    return ("<div class='cols3'>" + block("What was wrong", wrong) + block("What the fix does", changed)
            + block("What a user will notice, and the limits", notice) + "</div>")


def _fix_status(res, fix):
    r = res[res.fix == fix]
    if r.empty:
        return "<span class='pill mute'>not run</span>"
    if (r.outcome == "unexpected").any():
        return f"<span class='pill bad'>{int((r.outcome == 'unexpected').sum())} unexpected</span>"
    return "<span class='pill ok'>works</span>"


# ----------------------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------------------

def _spotlight_figure(sp):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.45, 0.25, 0.30], vertical_spacing=0.05,
                        subplot_titles=("Bottom-hole pressure", "Rate", "Shut-ins: true, old, new"))
    fig.add_trace(go.Scatter(x=sp["time"], y=sp["pressure"], mode="lines", line=dict(color="#495057", width=1),
                             name="pressure", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=sp["time"], y=sp["rate"], mode="lines", line=dict(color=RATE, width=1),
                             name="rate", showlegend=False), row=2, col=1)
    lanes = [("true shut-ins", sp["true"], TRUE, 3), ("old: shut-in", sp["old_shutin"], OLD, 2),
             ("new: shut-in", sp["new_shutin"], NEW, 1)]
    for label, ivs, color, y in lanes:
        first = True
        for a, b in ivs:
            fig.add_trace(go.Scatter(x=[a, b], y=[y, y], mode="lines", line=dict(color=color, width=16),
                                     name=label, legendgroup=label, showlegend=first,
                                     hovertemplate=f"{label}<br>%{{x:.1f}} h<extra></extra>"), row=3, col=1)
            first = False
    # old flowing intervals that swallowed real shut-ins
    first = True
    for a, b in sp["old_flowing"]:
        if any(a <= s and e <= b + 1 for s, e in sp["true"]):
            fig.add_trace(go.Scatter(x=[a, b], y=[2, 2], mode="lines", line=dict(color="#f2a5ae", width=16, dash="dot"),
                                     name="old: called flowing", legendgroup="oldflow", showlegend=first,
                                     hovertemplate="old: flowing %{x:.1f} h<extra></extra>"), row=3, col=1)
            first = False
    fig.update_yaxes(tickvals=[1, 2, 3], ticktext=["new", "old", "true"], range=[0.4, 3.6], row=3, col=1)
    fig.update_yaxes(title_text="bar", row=1, col=1)
    fig.update_xaxes(title_text="hours from start", row=3, col=1)
    fig.update_layout(height=560, template="plotly_white", margin=dict(t=40, l=60, r=20, b=50),
                      legend=dict(orientation="h", y=-0.12))
    return fig


def _history_figure(h1):
    fig = go.Figure()
    x = h1["history"].str.replace(", noise ", "<br>noise ", regex=False)
    fig.add_bar(x=x, y=h1["true_shutins"] - h1["old_found"], name="old: missed", marker_color=OLD)
    fig.add_bar(x=x, y=h1["true_shutins"] - h1["new_found"], name="new: missed", marker_color=NEW)
    fig.update_layout(barmode="group", height=330, template="plotly_white", yaxis_title="real shut-ins missed",
                      margin=dict(t=30, l=60, r=20, b=90), legend=dict(orientation="h", y=1.12))
    return fig


def _units_figure(u2, name):
    r = u2[u2.transient == name]
    if r.empty:
        return None
    r = r.iloc[0]
    def parse(text):
        out = dict.fromkeys(REGIME_COLORS, 0)
        for part in str(text).split(", "):
            if " " in part:
                k, v = part.rsplit(" ", 1)
                if k in out:
                    out[k] = int(v)
        return out
    bars = [("old, hours", parse(r["hours_counts"]))]
    for unit in ("seconds", "days"):
        if f"old_{unit}_counts" in r:
            bars.append((f"old, {unit}", parse(r[f"old_{unit}_counts"])))
    bars.append(("new, any unit", parse(r["hours_counts"])))
    fig = go.Figure()
    for reg, color in REGIME_COLORS.items():
        fig.add_bar(x=[b[0] for b in bars], y=[b[1][reg] for b in bars], name=reg, marker_color=color)
    fig.update_layout(barmode="stack", height=330, template="plotly_white", yaxis_title="points (of 500)",
                      title=dict(text=f"{name}: labels by time unit", font=dict(size=14)),
                      margin=dict(t=50, l=60, r=20, b=40))
    return fig


def _points_figure(p3):
    fig = go.Figure()
    x = p3["transient"] + "<br>" + p3["bad_points"].astype(str) + " " + p3["kind"]
    fig.add_bar(x=x, y=p3["old_changed"], name="old", marker_color=OLD)
    fig.add_bar(x=x, y=p3["new_changed"], name="new", marker_color=NEW)
    fig.update_layout(barmode="group", height=340, template="plotly_white",
                      yaxis_title="labels moved (of 500)", margin=dict(t=30, l=60, r=20, b=110),
                      legend=dict(orientation="h", y=1.12))
    return fig


# ----------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------

def write(out, info, res, h1, spot, u2, p3):
    passed = info["passed"]
    ref, cand = info["reference"], info["candidate"]
    n_bad = int((res.outcome == "unexpected").sum())
    parts = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
             f"initial-scale=1'><title>pta-learn reliability fixes: old vs new</title><style>{CSS}</style>"]
    if go is not None:
        parts.append(f"<script>{get_plotlyjs()}</script>")
    parts.append(f"<script>{JS}</script></head><body>")
    parts.append(f"<header><h1>pta-learn reliability fixes: old vs new <span class='pill verdict "
                 f"{'ok' if passed else 'bad'}'>{'PASS' if passed else 'FAIL'}</span></h1><p>old: public pta-learn "
                 f"{_esc(ref['version'])} &middot; new: this repository, branch {_esc(cand['branch'])} "
                 f"({_esc(cand['git'])}) &middot; {_esc(info['started'])}"
                 f"{' &middot; quick run' if info.get('quick') else ''}</p>"
                 "<nav class='toc'><a href='#fix1'>1. Missed shut-ins</a><a href='#fix2'>2. Time unit</a>"
                 "<a href='#fix3'>3. Non-positive derivative</a><a href='#unchanged'>Nothing else changed</a>"
                 "<a href='#all'>Every check</a></nav></header><main>")

    # verdict
    headline = ("All three fixes work, and nothing else changed." if passed else
                f"{n_bad} result(s) changed in a way the fixes don't explain. Look for red rows below.")
    parts.append(f"<div class='verdictbox {'ok' if passed else 'bad'}'><div class='big'>{_esc(headline)}</div><ul>"
                 + "".join(f"<li>{_esc(v)}</li>" for v in info["verdict_lines"]) + "</ul></div>")

    kp = []
    if len(h1):
        tot = int(h1.true_shutins.sum())
        kp.append(_kpi("1 · Real shut-ins found", f"{int(h1.old_found.sum())} → {int(h1.new_found.sum())}",
                       f"of {tot} in {len(h1)} synthetic histories, old → new",
                       "ok" if int(h1.new_found.sum()) == tot else "info"))
    if len(u2):
        oc = [c for c in u2.columns if c.startswith("old_") and c.endswith("_changed")]
        nc = [c for c in u2.columns if c.startswith("new_") and c.endswith("_changed") and "undeclared" not in c]
        kp.append(_kpi("2 · Labels that change with the unit", f"{int(u2[oc].values.max())} → {int(u2[nc].values.max())}",
                       f"worst case of 500, over {len(u2)} transients in seconds, minutes and days",
                       "ok" if int(u2[nc].values.max()) == 0 else "bad"))
    if len(p3):
        kp.append(_kpi("3 · Labels moved by bad points", f"{int(p3.old_changed.max())} → {int(p3.new_changed.max())}",
                       f"worst case of 500, over {len(p3)} broken transients", "ok" if p3.new_changed.max() == 0 else "bad"))
    u = res[res.fix == "Unchanged"]
    kp.append(_kpi("Should not change", f"{int((u.outcome == 'same').sum())}/{len(u)}", "identical to old",
                   "ok" if (u.outcome == "same").all() else "bad"))
    kp.append(_kpi("Unexpected changes", str(n_bad), "anything a fix doesn't explain", "ok" if n_bad == 0 else "bad"))
    parts.append(f"<div class='kpis'>{''.join(kp)}</div>")

    parts.append("<section><h2>How to read this</h2><p class='sub'>Old and new pta-learn run on the same inputs. "
                 "Every result lands in one of these groups:</p><p>"
                 f"{_pill('same')} old and new give identical results. Expected wherever a fix doesn't apply.<br>"
                 f"{_pill('intended change')} the result changed, and it is the fix working: checked against a known "
                 "answer (the true shut-in times, the labels in hours, the transient without the bad points).<br>"
                 f"{_pill('unexpected')} anything else. One of these makes the run FAIL.<br>"
                 f"{_pill('note')} a limit of a fix, shown so it isn't a surprise.</p></section>")
    if go is None:
        parts.append("<div class='note'>plotly is not installed, so the charts are left out; the tables are complete.</div>")

    # ---------------- fix 1
    parts.append(f"<section id='fix1'><h2>1. One missed shut-in corrupts its neighbours {_fix_status(res, 'Fix 1')}</h2>"
                 "<p class='sub'>tpmr.py, ti_workflow.py &middot; audit rank 1 (High)</p>")
    parts.append(_boxes(
        ["TPMR finds shut-in ends as pressure valleys with <code>find_peaks</code>. The default prominence comes from "
         "the pressure range, so a shut-in after a low rate (a small pressure drop) can fall below it.",
         "In the audit case a 7.9 bar drop was under the default 8.5 and was missed. The real 39-hour shut-in before "
         "it merged into one long interval, its weighted rate came out at 273, and rate validation then called it "
         "<b>flowing</b>. One miss cost two shut-ins.",
         "A shut-in near the end of the record was missed for the same reason."],
        ["When <code>ti_workflow</code> has rate data, every period where the rate is below the shut-in threshold "
         "for at least an hour must end in a detected valley. If it doesn't, the lowest pressure in that period "
         "is added as the shut-in end.",
         "It is only added if the pressure really fell: by more than 10 × the noise level (median absolute deviation "
         "of pressure differences) and 10 % of the prominence.",
         "If a shut-in start sits hours before the rate went to zero (after a rate step-down), it is moved to the "
         "pressure top at the moment the rate stopped. Each shut-in is then validated on its own."],
        ["<b>Default behaviour changes</b> only where TPMR missed a shut-in: you get more shut-ins and fewer long "
         "flowing intervals there, and a warning lists what was added or moved. On the repository's real data "
         "(ti_p/ti_r and C5R) nothing changes.",
         "Where a shut-in is recovered, the injection periods on either side are split by LMIR like any other, so "
         "the number of flowing intervals rises a little; LMIR itself is unchanged. A record that ends during a "
         "shut-in now has that shut-in end 3 samples before the last reading.",
         "<code>TPMR()</code> called on its own has no rate data and is unchanged. "
         "<code>ti_workflow(..., check_shutins_with_rate=False)</code> gives the old result.",
         "Limits: it needs rate data that drops to zero in shut-ins; periods shorter than 1 h or with a pressure drop "
         "under the noise floor are left alone; rate and pressure clocks more than max(1 h, 10 % of the shut-in) "
         "apart can stop it. The default prominence itself is unchanged, so without rate data a small shut-in is "
         "still missed. Start times on noisy data are still 1 to 3 hours off, as before."]))
    if spot and go is not None:
        o831 = [w for w in spot["old_wrate"] if w[0] <= 832 <= w[1]]
        parts.append("<h3>The audit's case, before and after</h3><p class='sub'>Synthetic injector, seed 3, noise 0.02 bar. "
                     "Old (red) merges the shut-ins at 831.7 h and 924.3 h into one interval"
                     + (f" with weighted rate {o831[0][2]:g}" if o831 else "")
                     + " and calls it flowing; new (blue) has both, matching the truth (green).</p>"
                     + _fig_html(_spotlight_figure(spot)))
    if len(h1):
        if go is not None:
            parts.append("<h3>Missed shut-ins per synthetic history</h3>" + _fig_html(_history_figure(h1)))
        t = h1[["history", "true_shutins", "old_found", "new_found", "old_relabelled_flowing", "new_relabelled_flowing",
                "old_false", "new_false", "old_flowing_intervals", "new_flowing_intervals", "old_extra_splits_per_100h",
                "new_extra_splits_per_100h", "old_start_err_h",
                "new_start_err_h", "added_by_rate_check", "starts_moved", "outcome"]].copy()
        t["outcome"] = t["outcome"].map(_pill)
        t.columns = ["history", "real shut-ins", "old found", "new found", "old: real ones called flowing",
                     "new: real ones called flowing", "old: not real", "new: not real", "old flowing intervals",
                     "new flowing intervals", "old: splits without a rate change per 100 h",
                     "new: splits without a rate change per 100 h", "old start error (h)", "new start error (h)", "added by rate check",
                     "starts moved", "outcome"]
        parts.append("<p class='sub'>Found = a detected shut-in starts within 3 h of the true start. Extra flowing "
                     "splits = flowing interval boundaries more than 3 h from any real rate change. Start error is the "
                     "median for found shut-ins. A history counts as fixed when something improved and nothing got "
                     "worse.</p>" + _table(t, "h1", numeric=t.columns[1:-1], html_cols=("outcome",)))
    real = res[(res.fix == "Fix 1") & (res.check == "Real data unchanged")]
    if len(real):
        r = real[["case", "old", "new", "outcome", "note"]].copy()
        r["outcome"] = r["outcome"].map(_pill)
        parts.append("<h3>Real data</h3>" + _table(r, "real1", html_cols=("outcome",)))
    parts.append("</section>")

    # ---------------- fix 2
    parts.append(f"<section id='fix2'><h2>2. Regime labels depend on the time unit {_fix_status(res, 'Fix 2')}</h2>"
                 "<p class='sub'>feature_extraction.py (PTAClassifier), pattern_recognition.py &middot; audit rank 2 (High)</p>")
    parts.append(_boxes(
        ["The wellbore-storage cut-off (<code>filter_value</code>) and its search bounds (−0.5 to 0.5) are absolute "
         "log10 time values, which only mean something in hours.",
         "In the audit the same transient gave 145 radial points in hours, 143 in seconds and 0 in days; the chosen "
         "filter value moved from −0.164 to 0.344."],
        ["New argument <code>PTAClassifier(time_unit='hours')</code>, also <code>'minutes'</code>, "
         "<code>'seconds'</code>, <code>'days'</code>. Time is converted to hours inside, so the bounds mean the "
         "same physical times whatever unit the data comes in.",
         "Output <code>Time</code> and <code>Log_time</code> stay in the unit you passed. "
         "<code>PatternRecognition.detect_features(time_unit=...)</code> passes it on.",
         "A warning appears when time values in 'hours' pass 100,000 (over 11 years), which usually means seconds."],
        ["<b>Default behaviour is unchanged</b>: in hours every label and output value is identical to before.",
         "<code>filter_value</code> is always reported in log10(hours), also when the data is in seconds.",
         "Limits: you have to say the unit. Data in seconds passed without <code>time_unit</code> still gets wrong "
         "labels (with the warning); data in days or minutes can't be detected at all.",
         "Why not the audit's \"decades from the transient's start\": that is unit-free, but it would change labels "
         "for hours data whose first point isn't near 1e-5 h, which is most real gauge data."]))
    if len(u2):
        if go is not None:
            name = u2.transient.iloc[0]
            f = _units_figure(u2, name)
            if f is not None:
                parts.append(f"<h3>The audit's transient ({_esc(name)})</h3>" + _fig_html(f))
        cols = ["transient", "hours_counts"]
        ren = {"hours_counts": "labels in hours (old = new)"}
        for unit in ("seconds", "minutes", "days"):
            if f"old_{unit}_changed" in u2:
                cols += [f"old_{unit}_changed", f"new_{unit}_changed"]
                ren.update({f"old_{unit}_changed": f"old: differ in {unit}", f"new_{unit}_changed": f"new: differ in {unit}"})
        cols += ["new_seconds_undeclared_changed"]
        ren["new_seconds_undeclared_changed"] = "new, seconds without time_unit"
        t = u2[cols].rename(columns=ren)
        parts.append("<p class='sub'>Labels (of 500) that differ from the same transient in hours.</p>"
                     + _table(t, "u2", numeric=[c for c in t.columns if c not in ("transient", ren["hours_counts"])]))
    parts.append("</section>")

    # ---------------- fix 3
    parts.append(f"<section id='fix3'><h2>3. Non-positive derivative points distort labels {_fix_status(res, 'Fix 3')}</h2>"
                 "<p class='sub'>feature_extraction.py (PTAClassifier.fit) &middot; audit rank 3 (High)</p>")
    parts.append(_boxes(
        ["The classifier takes log10 of the derivative. A zero or negative value gave −inf or NaN, which was then set "
         "to 0, the same as a derivative of exactly 1.",
         "In the audit, 6 negative points out of 130 changed 189 of 500 labels (radial 224 → 35). Dropping those 6 "
         "points instead changed none."],
        ["<code>fit()</code> leaves out points whose derivative is zero, negative or missing before resampling, so "
         "the derivative is interpolated across them from their neighbours.",
         "A warning gives the count; <code>clf.n_dropped_points</code> holds it."],
        ["<b>Clean data is unchanged</b>: identical labels and outputs.",
         "Data with bad points now gives the labels of the same transient without them, plus a warning. Missing "
         "(NaN) derivative values are handled the same way.",
         "Limits: a long run of bad points becomes one straight interpolated stretch; fewer than 2 good points "
         "raises an error. pta-learn's own Bourdet derivative takes the absolute value (audit rank 14), so this "
         "mostly matters for derivatives from other tools. Time ≤ 0 is a separate issue and not changed."]))
    if len(p3):
        if go is not None:
            parts.append("<h3>Labels moved by bad points, old vs new</h3>" + _fig_html(_points_figure(p3)))
        t = p3[["transient", "kind", "bad_points", "old_changed", "new_changed", "truth_radial", "old_radial",
                "new_radial", "warned", "outcome"]].copy()
        t["outcome"] = t["outcome"].map(_pill)
        t.columns = ["transient", "kind", "bad points", "old: labels moved", "new: labels moved",
                     "radial without bad points", "old radial", "new radial", "warning shown", "outcome"]
        parts.append("<p class='sub'>Labels moved = labels (of 500) that differ from the same transient with those "
                     "points removed.</p>" + _table(t, "p3", numeric=t.columns[2:8], html_cols=("outcome",)))
    parts.append("</section>")

    # ---------------- unchanged
    u = res[res.fix == "Unchanged"].copy()
    if len(u):
        g = u.groupby("check").agg(cases=("case", "size"), identical=("outcome", lambda s: int((s == "same").sum())))
        g = g.reset_index()
        g["result"] = [_pill("same") if a == b else _pill("unexpected") for a, b in zip(g.cases, g.identical)]
        parts.append("<section id='unchanged'><h2>Nothing else changed</h2><p class='sub'>Places where old and new must "
                     "agree exactly: same values, same NaN positions, same types.</p>"
                     + _table(g, "unch", numeric=("cases", "identical"), html_cols=("result",)))
        if info.get("pytest"):
            parts.append(f"<p class='sub'>Repository tests: {_esc(info['pytest']['summary'])} "
                         f"({info['pytest']['seconds']} s).</p>")
        parts.append("</section>")

    # ---------------- everything
    a = res.copy()
    a["outcome"] = a["outcome"].map(_pill)
    parts.append("<section id='all'><h2>Every check</h2><details><summary>Show all "
                 f"{len(res)} checks</summary>" + _table(a, "all", html_cols=("outcome",), filter_box=True)
                 + "</details></section>")

    env = info["env"]
    parts.append(f"<footer>Old: {_esc(ref['origin'])}. New: {_esc(cand['src'])} at {_esc(cand['git'])}. "
                 f"Python {_esc(env['python'])}, numpy {_esc(env['numpy'])}, pandas {_esc(env['pandas'])}, "
                 f"plotly {_esc(env['plotly'])}, {_esc(env['platform'])}. Run time {info['duration_s']:.0f} s.</footer>")
    parts.append("</main></body></html>")
    (out / REPORT_NAME).write_text("".join(parts), encoding="utf-8")
