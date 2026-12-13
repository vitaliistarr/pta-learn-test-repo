"""Run all six speed-up validation suites on the same data and write one combined report.

    python run_all_validations.py path/to/datasets --out my_results

Each suite compares this repository's pta-learn with public pta-learn (downloaded from PyPI, or
--reference-src) on the given data plus its own synthetic cases, and writes its own report into
<out>/<suite>/. This script runs them one after another (so their timings don't disturb each other) and
writes, in <out>:

    all_validations_report.html    one page: verdict and speed of every suite, links to each full report
    all_validations_summary.md     the same as text
    all_validations.json           exit codes, verdicts and file paths, for scripts

Exit code 0 when every suite ran and passed, 1 when any suite failed, 2 when a suite could not run
(for example a folder with none of the inputs that suite reads).

    --data-only        no synthetic or stress groups: speed figures come from your data (the repository's
                       two small reference groups and the built-in edge cases still run); overrides --quick
    --quick            each suite's smaller quick run (about 15 minutes for all six on 4 cores)
    --suites a,b       run only these suites
    --<suite>-args "..."   extra options for one suite, e.g. --detect_features-args "--n-jobs 2"

See ALL_SPEEDUPS.md for what each suite checks.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import html
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# name, title, what it validates, options that leave only the user's data
SUITES = [
    ("detect_features", "detect_features",
     "Flow-regime detection per transient (compiled Theil-Sen and distance kernels, n_jobs)",
     ["--models", "none", "--stress", "none", "--synthetic-groups", "0"]),
    ("hyperparam_search", "Hyper-parameter search",
     "detect_features with fast_search=True, and the default search replayed exactly",
     ["--models", "none", "--stress", "none", "--synthetic-groups", "0"]),
    ("pattern_search", "Pattern search",
     "Stable-pattern search across transients (get_interval / get_stable_pattern)",
     ["--models", "none", "--stress", "none", "--synthetic-groups", "0", "--labels", "none",
      "--repo-only-sizes", "none"]),
    ("weighted_rate", "Weighted average rate",
     "calculate_weighted_averaged_rate inside the transient identification workflow",
     ["--models", "none", "--no-repo-data"]),
    ("quality_scores", "Transient quality scores",
     "compute_scores (Wilcoxon tests, time windows)",
     ["--models", "none", "--stress", "none", "--no-repo-data"]),
    ("import_plots", "Import time and plotting",
     "import pta_learn, first-call time, figures released in batch scripts",
     ["--models", "none", "--stress", "none", "--synthetic-groups", "0", "--histories", "none"]),
]
NAMES = [s[0] for s in SUITES]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("paths", nargs="*", help="data folders passed to every suite (app datasets with _aw/, "
                                            "CSV group folders, or folders of them)")
    p.add_argument("--out", help="output folder (default: all_validations_results/<timestamp>)")
    p.add_argument("--suites", default=",".join(NAMES), help=f"comma list of suites (default all: {','.join(NAMES)})")
    p.add_argument("--quick", action="store_true", help="each suite's smaller quick run")
    p.add_argument("--data-only", action="store_true",
                   help="skip synthetic and stress groups, so the speed figures come from your data only")
    p.add_argument("--reference-version", help="public pta-learn version to compare with (default: each suite's)")
    p.add_argument("--reference-src", help="path to a public pta_learn package folder to use as the reference")
    p.add_argument("--cache-dir", help="where the downloaded public wheel goes (shared by all suites)")
    p.add_argument("--python", default=sys.executable, help="Python interpreter for the suites")
    for name in NAMES:
        p.add_argument(f"--{name}-args", default="", metavar="OPTIONS", help=f"extra options for {name}")
    args = p.parse_args(argv)
    chosen = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in NAMES]
    if unknown:
        p.error(f"unknown suite(s) {unknown}; choose from {NAMES}")
    args.suites = chosen
    return args


def suite_command(args, name, data_only_opts, out_dir):
    cmd = [args.python, str(ROOT / f"{name}_validation" / "run_validation.py"),
           *[str(Path(x).resolve()) for x in args.paths], "--out", str(out_dir)]
    if args.quick and not args.data_only:   # --quick would bring back synthetic groups in some suites
        cmd.append("--quick")
    if args.data_only:
        cmd += data_only_opts
    for opt in ("reference_version", "reference_src", "cache_dir"):
        value = getattr(args, opt)
        if value:
            cmd += [f"--{opt.replace('_', '-')}", str(Path(value).resolve()) if opt != "reference_version" else value]
    cmd += shlex.split(getattr(args, f"{name}_args"))
    return cmd


def run_suite(cmd, log_path):
    """Run one suite, echo its output and keep a copy; return (exit code, last lines, seconds)."""
    t0 = time.perf_counter()
    tail = []
    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=env, cwd=str(ROOT))
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            tail = (tail + [line.rstrip("\n")])[-40:]
        code = proc.wait()
    return code, tail, time.perf_counter() - t0


def headline(summary_text):
    """First line of a suite summary, its first bullet points, and (when those give no time) the first table
    of its Speed section."""
    lines = summary_text.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else ""
    bullets = []
    for line in lines[1:]:
        if line.startswith("## "):
            if bullets:
                break
            continue
        if line.startswith("- "):
            bullets.append(line[2:].strip())
    speed = []
    if not any("→" in b or "->" in b for b in bullets):
        section = None
        for line in lines:
            if line.startswith("## "):
                section = line[3:].strip().lower()
                if speed:
                    break
                continue
            if section and section.startswith(("speed", "totals")):
                if line.startswith("|"):
                    speed.append(line)
                elif speed:
                    break
    return title, bullets, speed


def md_table_rows(table_lines):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table_lines]
    return [r for r in rows if not all(set(c) <= set("-: ") for c in r)]


def collect(name, out_dir, code, tail, seconds):
    info = {"suite": name, "exit_code": code, "seconds": round(seconds, 1), "folder": out_dir.name}
    run_info = out_dir / "run_info.json"
    summary = out_dir / f"{name}_validation_summary.md"
    report = out_dir / f"{name}_validation_report.html"
    if run_info.is_file():
        try:
            info["passed"] = bool(json.loads(run_info.read_text(encoding="utf-8")).get("passed"))
        except (OSError, ValueError):
            info["passed"] = code == 0
        info["status"] = "PASS" if info["passed"] and code == 0 else "FAIL"
    else:
        info["passed"] = False
        info["status"] = "DID NOT RUN"
    finals = [t for t in tail if t.startswith(("PASS:", "FAIL:"))]
    info["result_line"] = finals[-1] if finals else ""
    if info["status"] == "DID NOT RUN":
        info["message"] = next((t for t in reversed(tail) if t.strip()), f"exit code {code}")
    if summary.is_file():
        info["summary"] = f"{out_dir.name}/{summary.name}"
        info["title"], info["bullets"], info["speed_table"] = headline(summary.read_text(encoding="utf-8"))
    else:
        info["bullets"], info["speed_table"] = [], []
    if report.is_file():
        info["report"] = f"{out_dir.name}/{report.name}"
    info["log"] = f"{out_dir.name}/console.log"
    return info


def verdict(results):
    if any(r["status"] == "FAIL" for r in results):
        return "FAIL", 1
    if any(r["status"] == "DID NOT RUN" for r in results):
        return "INCOMPLETE", 2
    return "PASS", 0


def md_text(s):
    return s.replace("|", "\\|")


def write_summary(out, args, results, overall, started, total_s):
    titles = {s[0]: (s[1], s[2]) for s in SUITES}
    lines = [f"# All speed-up validations: {overall}", "",
             f"Started {started}, {total_s / 60:.1f} min in all. "
             f"Data: {', '.join(args.paths) if args.paths else 'none given (synthetic and built-in cases only)'}"
             + (" (data only)" if args.data_only else "") + (" (quick run)" if args.quick else "") + ".", "",
             "| suite | checks | verdict | minutes |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {titles[r['suite']][0]} | {md_text(titles[r['suite']][1])} | **{r['status']}** | "
                     f"{r['seconds'] / 60:.1f} |")
    for r in results:
        lines += ["", f"## {titles[r['suite']][0]}: {r['status']}", ""]
        if r.get("message"):
            lines.append(f"The suite stopped before checking anything: `{r['message']}`")
        if r.get("result_line"):
            lines.append(r["result_line"])
            lines.append("")
        lines += [f"- {b}" for b in r["bullets"]]
        if r.get("speed_table"):
            lines += ["", *r["speed_table"]]
        links = [f"[{k}]({r[k]})" for k in ("report", "summary", "log") if r.get(k)]
        lines += ["", "Files: " + ", ".join(links)]
    (out / "all_validations_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_CODE = re.compile(r"`(.+?)`")


def inline(s):
    s = html.escape(s)
    s = _MD_BOLD.sub(r"<b>\1</b>", s)
    return _MD_CODE.sub(r"<code>\1</code>", s)


def write_report(out, args, results, overall, started, total_s):
    titles = {s[0]: (s[1], s[2]) for s in SUITES}
    colour = {"PASS": "#1a7f37", "FAIL": "#cf222e", "DID NOT RUN": "#9a6700", "INCOMPLETE": "#9a6700"}
    data = ", ".join(html.escape(p) for p in args.paths) if args.paths else \
        "none given (synthetic and built-in cases only)"
    rows, cards = [], []
    for r in results:
        name, what = titles[r["suite"]]
        link = f'<a href="{html.escape(r["report"])}">full report</a>' if r.get("report") else ""
        rows.append(f'<tr><td><a href="#{r["suite"]}">{html.escape(name)}</a></td><td>{html.escape(what)}</td>'
                    f'<td style="color:{colour[r["status"]]};font-weight:600">{r["status"]}</td>'
                    f'<td>{r["seconds"] / 60:.1f}</td><td>{link}</td></tr>')
        body = []
        if r.get("message"):
            body.append(f'<p>The suite stopped before checking anything: <code>{html.escape(r["message"])}</code></p>')
        if r.get("result_line"):
            body.append(f"<p><b>{inline(r['result_line'])}</b></p>")
        if r["bullets"]:
            body.append("<ul>" + "".join(f"<li>{inline(b)}</li>" for b in r["bullets"]) + "</ul>")
        rows_ = md_table_rows(r.get("speed_table") or [])
        if rows_:
            head, *rest = rows_
            body.append("<p>Speed:</p><table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"
                        + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in rest)
                        + "</table>")
        files = [f'<a href="{html.escape(r[k])}">{label}</a>'
                 for k, label in (("report", "full report"), ("summary", "summary"), ("log", "console log"))
                 if r.get(k)]
        body.append("<p class=files>" + " · ".join(files) + "</p>")
        cards.append(f'<section id="{r["suite"]}"><h2>{html.escape(name)} '
                     f'<span style="color:{colour[r["status"]]}">{r["status"]}</span></h2>{"".join(body)}</section>')
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>All speed-up validations: {overall}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;
color:#1f2328;line-height:1.45}}
h1 span,h2 span{{font-weight:700}} table{{border-collapse:collapse;width:100%;margin:1em 0}}
td,th{{border-bottom:1px solid #d0d7de;padding:.45em .6em;text-align:left;vertical-align:top}}
th{{background:#f6f8fa}} section{{border:1px solid #d0d7de;border-radius:8px;padding:.2em 1.2em;margin:1.2em 0}}
code{{background:#f6f8fa;padding:0 .3em;border-radius:4px}} .files{{color:#59636e}} .meta{{color:#59636e}}
</style></head><body>
<h1>All speed-up validations: <span style="color:{colour[overall]}">{overall}</span></h1>
<p class=meta>Started {html.escape(started)}, {total_s / 60:.1f} min in all. Data: {data}
{" (data only)" if args.data_only else ""}{" (quick run)" if args.quick else ""}.
Each suite compares this repository's pta-learn with public pta-learn on the same inputs.</p>
<table><tr><th>suite</th><th>checks</th><th>verdict</th><th>minutes</th><th></th></tr>{"".join(rows)}</table>
{"".join(cards)}
</body></html>
"""
    path = out / "all_validations_report.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(argv=None):
    args = parse_args(argv)
    started = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    out = Path(args.out) if args.out else \
        ROOT / "all_validations_results" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for p in args.paths:
        if not Path(p).exists():
            sys.exit(f"Not found: {p}")
    t0 = time.perf_counter()
    results = []
    for name, title, _, data_only_opts in SUITES:
        if name not in args.suites:
            continue
        suite_out = out / name
        suite_out.mkdir(parents=True, exist_ok=True)
        cmd = suite_command(args, name, data_only_opts, suite_out)
        print(f"\n===== {title} ({len(results) + 1}/{len(args.suites)}) =====", flush=True)
        code, tail, seconds = run_suite(cmd, suite_out / "console.log")
        results.append(collect(name, suite_out, code, tail, seconds))
        print(f"===== {title}: {results[-1]['status']} ({seconds / 60:.1f} min) =====", flush=True)
    overall, code = verdict(results)
    total_s = time.perf_counter() - t0
    (out / "all_validations.json").write_text(json.dumps({"started": started, "verdict": overall,
                                                          "paths": args.paths, "quick": args.quick,
                                                          "data_only": args.data_only, "suites": results},
                                                         indent=2), encoding="utf-8")
    write_summary(out, args, results, overall, started, total_s)
    report = write_report(out, args, results, overall, started, total_s)
    print(f"\n{overall}: " + ", ".join(f"{r['suite']} {r['status']}" for r in results))
    print(f"Report: {report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
