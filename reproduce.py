"""Run the manuscript checks and compare to independent saved results.

Run 'python reproduce.py quick' for the short path. 'python reproduce.py'
adds the graph experiments and figures. The historical pilots are optional.
"""

import argparse
import csv
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
BUILD = ROOT / "build"
QUICK = ("gradients", "examples", "verify_sharp", "six", "switches", "states", "panels")
GRAPHS = ("cover_audit", "observations", "pair_tests")  # cover_audit runs cover.py too
EXTRAS = (
    "concept_graph_pilot",
    "threshold_checks",
    "multicopy_thresholds",
    "pillar2_checks",
    "entanglement_concept_graph",
    "codex_referee",
    "ref_multicopy",
    "ref_separation",
    "review_access",
    "review_switch",
)
TIMINGS = {"cpu_seconds", "elapsed_seconds", "runtime_seconds", "seconds"}
ENV = dict(
    os.environ,
    PYTHONUTF8="1",
    MPLBACKEND="Agg",
    OPENBLAS_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(expected, actual, label):
    """Check all keys, array lengths and leaves. Keep integer comparisons exact."""
    if type(expected) is not type(actual):
        raise ValueError(
            f"{label} changed type from {type(expected).__name__} to {type(actual).__name__}"
        )
    if isinstance(expected, dict):
        missing = expected.keys() ^ actual.keys()
        check(not missing, f"{label} has different keys {missing}")
        for key in expected:
            compare(expected[key], actual[key], f"{label}/{key}")
    elif isinstance(expected, list):
        check(len(actual) == len(expected), f"{label} changed length")
        for i, (x, y) in enumerate(zip(expected, actual)):
            compare(x, y, f"{label}[{i}]")
    else:
        same = expected == actual
        if isinstance(expected, float):
            same = math.isfinite(actual) and math.isclose(
                expected, actual, rel_tol=2e-8, abs_tol=2e-10
            )
        check(same, f"{label} expected {expected!r}, obtained {actual!r}")


def data(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_result(name, optional=False):
    base = ROOT / "extras" / "reference" if optional else REFERENCE
    output = BUILD / ("extras" if optional else "results")
    expected = data(base / f"{name}.json")
    actual = data(output / f"{name}.json")
    for record in (expected, actual):
        if isinstance(record, dict):
            for key in TIMINGS | {"python", "numpy", "scipy"}:
                record.pop(key, None)
        if name == "cover_audit":
            # Byte hashes record the historical code and machine. Check all numerical data.
            for field in ("input_sha256", "original", "replay", "byte_identical"):
                record["replay"].pop(field)
    compare(expected, actual, name)


def run(script, outputs=()):
    """Remove only expected generated outputs so that stale files cannot pass."""
    for output in outputs:
        output.unlink(missing_ok=True)
    label = Path(script).stem
    log = BUILD / "logs" / f"{label}.txt"
    print(f"  Running {script}", flush=True)
    status = subprocess.run(
        [sys.executable, "-u", "-X", "faulthandler", "-B", str(ROOT / script)],
        env=ENV,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log.write_bytes(status.stdout)
    if status.returncode:
        print(log.read_text(encoding="utf-8", errors="replace")[-2000:], file=sys.stderr)
        raise RuntimeError(f"{script} failed ({status.returncode}). Read {log.relative_to(ROOT)}.")
    for output in outputs:
        check(output.is_file() and output.stat().st_size, f"Missing output {output.name}")
    return log


def numerical_batch(names):
    for name in names:
        produced = ("cover", "cover_audit") if name == "cover_audit" else (name,)
        run(f"numerics/{name}.py", [BUILD / "results" / f"{key}.json" for key in produced])
        for key in produced:
            compare_result(key)


def certificate_table():
    """Compare the two integer enumerations with the table in Supplementary Note 12."""
    full = data(BUILD / "results" / "six.json")
    normal = data(BUILD / "results" / "verify_sharp.json")
    with (REFERENCE / "certificates.csv").open(newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    check(len(table) == len(full) == len(normal) == 10, "Expected ten sign orbits")
    bounds = []
    for i, printed in enumerate(table):
        a, b = full[str(i)], normal[str(i)]
        check(all(str(a[key]) == val for key, val in printed.items()), f"Note 12 row {i + 1}")
        check(a["labelled_patterns"] == 32 * b["sign_patterns"], f"Orbit size {i + 1}")
        bound = Fraction(a["numerator"], a["denominator"])
        check(bound == Fraction(b["upper"]) == Fraction(a["upper"]), f"Ratio {i + 1}")
        if i < 9:
            check(3 * bound <= Fraction(2499, 1000), f"Rescaled first-nine bound {i + 1}")
        bounds.append(bound)
    check(sum(v["labelled_patterns"] for v in full.values()) == 32768, "Incomplete coverage")
    check(max(bounds) == Fraction(5, 6), "Unexpected certificate maximum")
    print("  All 10 rows agree. The largest certified upper bound is 5/6.")


def cell(text):
    """Preserve even the largest integer copy caps exactly."""
    try:
        return int(text)
    except ValueError:
        pass
    try:
        value = float(text)
        return value if math.isfinite(value) else text  # 'inf' denotes an unbounded supremum
    except ValueError:
        return text


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return [[cell(entry) for entry in row] for row in csv.reader(handle)]


def figures():
    directory = BUILD / "figures"
    tables = sorted((REFERENCE / "figures").glob("*.csv"))
    stems = sorted(p.stem for p in (REFERENCE / "figures").glob("*.png"))
    check(len(tables) == 9 and len(stems) == 4, "Missing figure references")
    outputs = [directory / p.name for p in tables]
    outputs.extend(directory / f"{stem}.{ext}" for stem in stems for ext in ("pdf", "png"))
    run("plots/generate_figures.py", outputs)
    for saved in tables:
        compare(rows(saved), rows(directory / saved.name), saved.name)
    for stem in stems:
        for ext, magic in (("png", b"\x89PNG"), ("pdf", b"%PDF-")):
            check(
                (directory / f"{stem}.{ext}").read_bytes().startswith(magic),
                f"Bad {ext} for {stem}",
            )
    # Reconcile the independent bit-flip and singular-value implementation with the plot data.
    panels = data(BUILD / "results" / "panels.json")
    sample = [line[:3] for line in panels["cluster_g_d2_d4_gap"]]
    plotted = [line[:3] for line in rows(directory / "fig3b_cluster.csv")[1:]]
    check(len(sample) == len(plotted) == 45, "Incomplete cluster grid")
    err = max(abs(x - y) for a, b in zip(sample, plotted) for x, y in zip(a, b))
    check(err < 1e-12, "Cluster data disagree with the independent calculation")
    caps = panels["copy_m_fresh_joint_recLB_posLB_freshCross_jointCross"]
    plot_caps = rows(directory / "fig5b_bounds.csv")[1:]
    check(len(caps) == len(plot_caps) == 38, "Incomplete cap grid")
    for m, first, joint, lower, positivity, ok1, ok2 in caps:
        compare(
            [m, lower, first, joint, positivity, int(ok1), int(ok2)],
            plot_caps[m - 5],
            f"caps m={m}",
        )
    print(f"  All 9 CSVs agree. Maximum difference on the 45-point cluster grid is {err:.3g}.")
    print("  The joint and separate caps first beat the record lower bound at m=14 and 33.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", choices=("all", "quick", "graphs", "figures", "extras"), nargs="?", default="all"
    )
    group = parser.parse_args().group
    if not __debug__:
        parser.error("Use ordinary Python without -O. The checks require assertions.")
    (BUILD / "logs").mkdir(exist_ok=True, parents=True)
    summary = BUILD / f"{group}.json"
    summary.unlink(missing_ok=True)
    start = time.monotonic()
    if group in ("quick", "all"):
        run("examples/bottleneck.py")
        numerical_batch(QUICK)
        certificate_table()
    if group in ("graphs", "all"):
        numerical_batch(GRAPHS)
        print("  Graph checks cover 80 flow comparisons and 5,470 graph and cost combinations.")
    if group in ("figures", "all"):
        if group == "figures":
            numerical_batch(("panels",))
        figures()
    if group == "extras":
        for name in EXTRAS:
            if name == "concept_graph_pilot":
                log = run(f"extras/{name}.py")
                transcript = log.read_text(encoding="utf-8")
                check(
                    "Placements where classical risk is lower after the edit: 12 / 12"
                    in transcript,
                    "Recheck the pilot comparison",
                )
            else:
                run(f"extras/{name}.py", [BUILD / "extras" / f"{name}.json"])
                compare_result(name, optional=True)
    from importlib.metadata import version

    report = {
        "group": group,
        "passed": True,
        "python": platform.python_version(),
        "seconds": round(time.monotonic() - start, 2),
        "libraries": {p: version(p) for p in ("numpy", "scipy", "matplotlib")},
    }
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"PASS  {group} ({report['seconds']} seconds). Outputs are under build/.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"FAIL  {exc}")
