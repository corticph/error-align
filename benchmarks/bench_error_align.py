"""Peak-RSS and wall-time benchmark for error_align().

Each (case, run) pair executes in its own subprocess, so the peak RSS is
attributable to a single error_align() call. Peak RSS is read from
resource.getrusage(RUSAGE_SELF).ru_maxrss: bytes on macOS, KiB on Linux.
Wall time is measured around the error_align() call, excluding interpreter
startup and case generation.

Cases (deterministic, seeded):
    identity:  hyp == ref, 500 words (sanity).
    realistic:  500 words with every 20th word substituted, ~5% (sanity).
    rewrite:    same-length full rewrite, 500 completely different words.
    repeat3x:  3x repeated tokens, 500 -> 1500 tokens from a 5-token cycle.
    garbage3x: 3x unmatchable garbage, 500 -> 1500 distinct tokens.

All hypothesis words are disjoint from the reference words, so the word-level
pass finds no unambiguous matches and the full span reaches the character-level
beam search. This is the worst-case shape for that path.

Usage:
    poetry run python benchmarks/bench_error_align.py --case all --runs 3 \
        --label before --out <dir>
    poetry run python benchmarks/bench_error_align.py --case all --runs 3 \
        --label after --out <dir> --compare <dir>/before

The --compare mode asserts that the serialized Alignments are identical to the
recorded label and exits non-zero on any difference.

Results are written to <out>/<label>/<case>.ops.json (serialized Alignments)
and <out>/<label>/summary.json (per-run measurements and medians).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import statistics
import subprocess
import sys
import time

CASES = ("identity", "realistic", "rewrite", "repeat3x", "garbage3x")

CONSONANTS = "bcdfghklmnprstvz"
VOWELS = "aeiou"
RESULT_MARKER = "EA-BENCH-RESULT "


def _pseudo_words(rng: random.Random, count: int, exclude: set[str], min_len: int = 4, max_len: int = 8) -> list[str]:
    """Generate unique pseudo-words of alternating consonants and vowels.

    The words share the character alphabet with regular text, but never equal
    any word in the exclude set, so word-level matches are absent by design.
    """
    words: list[str] = []
    while len(words) < count:
        length = rng.randint(min_len, max_len)
        word = "".join(rng.choice(CONSONANTS) if i % 2 == 0 else rng.choice(VOWELS) for i in range(length))
        if word not in exclude:
            words.append(word)
            exclude.add(word)
    return words


def make_case(name: str) -> tuple[str, str]:
    """Generate the (ref, hyp) text pair for a benchmark case."""
    rng = random.Random(1234)
    ref_words = _pseudo_words(rng, 500, set())
    ref = " ".join(ref_words)

    if name == "identity":
        return ref, ref

    if name == "realistic":
        # Substitute every 20th word: 25 of 500 = ~5% substitutions.
        words = list(ref_words)
        substitutions = _pseudo_words(rng, 25, set(ref_words))
        for i, word in zip(range(0, 500, 20), substitutions, strict=True):
            words[i] = word
        return ref, " ".join(words)

    if name == "rewrite":
        hyp_words = _pseudo_words(rng, 500, set(ref_words))
        return ref, " ".join(hyp_words)

    if name == "repeat3x":
        cycle = _pseudo_words(rng, 5, set(ref_words))
        return ref, " ".join(cycle[i % len(cycle)] for i in range(1500))

    if name == "garbage3x":
        hyp_words = _pseudo_words(rng, 1500, set(ref_words))
        return ref, " ".join(hyp_words)

    raise ValueError(f"Unknown case: {name}. Valid cases: {CASES}")


def serialize_alignments(alignments) -> list[dict]:
    """Serialize Alignments to a canonical, JSON-compatible representation."""
    return [
        {
            "op_type": alignment.op_type.name,
            "ref_slice": [alignment.ref_slice.start, alignment.ref_slice.stop] if alignment.ref_slice else None,
            "hyp_slice": [alignment.hyp_slice.start, alignment.hyp_slice.stop] if alignment.hyp_slice else None,
            "ref": alignment.ref,
            "hyp": alignment.hyp,
            "left_compound": alignment.left_compound,
            "right_compound": alignment.right_compound,
        }
        for alignment in alignments
    ]


def _ru_maxrss_bytes() -> int:
    """Read the peak RSS of this process in bytes (macOS reports bytes, Linux KiB)."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def run_child(case: str) -> None:
    """Run a single benchmark case in this process and print one result line."""
    import error_align as error_align_pkg
    from error_align import core, error_align

    ref, hyp = make_case(case)
    baseline_rss = _ru_maxrss_bytes()

    start = time.perf_counter()
    alignments = error_align(ref, hyp)
    wall_s = time.perf_counter() - start

    peak_rss = _ru_maxrss_bytes()
    ops = serialize_alignments(alignments)
    ops_json = json.dumps(ops, sort_keys=True)
    result = {
        "case": case,
        "wall_s": round(wall_s, 3),
        "baseline_rss_bytes": baseline_rss,
        "peak_rss_bytes": peak_rss,
        "rss_delta_bytes": peak_rss - baseline_rss,
        "num_alignments": len(alignments),
        "ops_sha256": hashlib.sha256(ops_json.encode()).hexdigest(),
        "using_cpp": core.USING_CPP,
        "package": error_align_pkg.__file__,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "ops": ops,
    }
    print(RESULT_MARKER + json.dumps(result))


def _fmt_bytes(num_bytes: int) -> str:
    """Format bytes as a decimal MB/GB string."""
    if abs(num_bytes) >= 1_000_000_000:
        return f"{num_bytes / 1_000_000_000:.2f} GB"
    if abs(num_bytes) >= 1_000_000:
        return f"{num_bytes / 1_000_000:.1f} MB"
    return f"{num_bytes / 1_000:.0f} kB"


def _parse_child_result(stdout: str) -> dict:
    """Parse the result line from a child process."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            return json.loads(line[len(RESULT_MARKER) :])
    raise RuntimeError("Child process printed no result line.")


def run_case(case: str, runs: int, label: str, out_dir: str, timeout_s: int) -> dict:
    """Run a case N times in fresh subprocesses and aggregate the medians."""
    runs_data = []
    saved_ops = None
    for run_idx in range(runs):
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--child", "--case", case],
                capture_output=True,
                text=True,
                timeout=timeout_s or None,
            )
        except subprocess.TimeoutExpired:
            runs_data.append({"case": case, "run": run_idx, "status": f"timeout after {timeout_s}s"})
            break
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip().splitlines()
            reason = detail[-1] if detail else f"exit code {proc.returncode}"
            runs_data.append({"case": case, "run": run_idx, "status": f"failed: {reason}"})
            break

        payload = _parse_child_result(proc.stdout)
        ops = payload.pop("ops")
        expected_hash = hashlib.sha256(json.dumps(ops, sort_keys=True).encode()).hexdigest()
        if expected_hash != payload["ops_sha256"]:
            raise RuntimeError(f"Hash mismatch between ops payload and hash for case {case}, run {run_idx}.")
        if saved_ops is None:
            saved_ops = ops
        elif ops != saved_ops:
            raise RuntimeError(f"Alignments differ between runs of case {case} (run {run_idx}).")

        runs_data.append({"case": case, "run": run_idx, "status": "ok", **payload})

    ok_runs = [r for r in runs_data if r.get("status") == "ok"]
    summary = {
        "case": case,
        "label": label,
        "runs": runs_data,
        "num_ok_runs": len(ok_runs),
    }
    if ok_runs:
        summary["median_wall_s"] = statistics.median(r["wall_s"] for r in ok_runs)
        summary["median_peak_rss_bytes"] = statistics.median(r["peak_rss_bytes"] for r in ok_runs)
        summary["median_baseline_rss_bytes"] = statistics.median(r["baseline_rss_bytes"] for r in ok_runs)
        summary["median_rss_delta_bytes"] = statistics.median(r["rss_delta_bytes"] for r in ok_runs)
        summary["num_alignments"] = ok_runs[0]["num_alignments"]
        summary["ops_sha256"] = ok_runs[0]["ops_sha256"]
        summary["using_cpp"] = ok_runs[0]["using_cpp"]
        if saved_ops is not None:
            with open(f"{out_dir}/{label}/{case}.ops.json", "w") as f:
                json.dump(saved_ops, f, sort_keys=True)
    return summary


def compare_labels(summaries: list[dict], out_dir: str, label: str, compare_dir: str) -> bool:
    """Assert that serialized Alignments are identical between two labels."""
    identical = True
    for summary in summaries:
        case = summary["case"]
        recorded_path = f"{compare_dir}/{case}.ops.json"
        try:
            with open(recorded_path) as f:
                recorded = json.load(f)
        except FileNotFoundError:
            print(f"[compare] {case}: no recorded ops at {recorded_path}, marking comparison as failed")
            identical = False
            continue
        with open(f"{out_dir}/{label}/{case}.ops.json") as f:
            current = json.load(f)
        if current == recorded:
            print(f"[compare] {case}: alignments IDENTICAL to {compare_dir}")
        else:
            print(f"[compare] {case}: alignments DIFFER from {compare_dir}")
            identical = False
    return identical


def run_suite(cases: list[str], runs: int, label: str, out_dir: str, compare_dir: str | None, timeout_s: int) -> int:
    """Run all requested cases and print a summary table."""
    import os

    os.makedirs(f"{out_dir}/{label}", exist_ok=True)

    summaries = [run_case(case, runs, label, out_dir, timeout_s) for case in cases]

    header = f"{'case':<12} {'wall_s':>10} {'peak RSS':>12} {'delta':>12} {'alignments':>11} {'status':>8}"
    print(f"\nlabel={label} runs={runs} (medians of successful runs)\n{header}")
    for summary in summaries:
        if summary.get("num_ok_runs"):
            wall = f"{summary['median_wall_s']:.2f}"
            peak = _fmt_bytes(summary["median_peak_rss_bytes"])
            delta = _fmt_bytes(summary["median_rss_delta_bytes"])
            num = str(summary["num_alignments"])
            status = f"ok x{summary['num_ok_runs']}"
        else:
            wall, peak, delta, num = "-", "-", "-", "-"
            status = summary["runs"][-1]["status"]
        print(f"{summary['case']:<12} {wall:>10} {peak:>12} {delta:>12} {num:>11} {status:>8}")

    with open(f"{out_dir}/{label}/summary.json", "w") as f:
        json.dump(summaries, f, indent=2, sort_keys=True)

    if any(summary["num_ok_runs"] == 0 for summary in summaries):
        print("[bench] incomplete runs: some cases had no successful run; not comparing")
        return 3
    if compare_dir:
        return 0 if compare_labels(summaries, out_dir, label, compare_dir) else 2
    return 0


def main() -> None:
    """Parse arguments and dispatch to the child or suite runner."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--child", action="store_true", help="Run a single case in-process (internal).")
    parser.add_argument("--case", required=True, help=f"Case name or comma-separated list, or 'all': {CASES}")
    parser.add_argument("--runs", type=int, default=3, help="Runs per case (default: 3)")
    parser.add_argument("--label", default="run", help="Label for this measurement, e.g. 'before' or 'after'")
    parser.add_argument("--out", default="bench_results", help="Output directory for results")
    parser.add_argument("--compare", default=None, help="Directory with recorded ops to compare against")
    parser.add_argument("--timeout-s", type=int, default=3600, help="Per-run subprocess timeout in seconds")
    args = parser.parse_args()

    if args.child:
        run_child(args.case)
        return

    if args.case == "all":
        cases = list(CASES)
    else:
        cases = [case.strip() for case in args.case.split(",")]
        for case in cases:
            if case not in CASES:
                parser.error(f"Unknown case: {case}. Valid cases: {CASES}")

    sys.exit(run_suite(cases, args.runs, args.label, args.out, args.compare, args.timeout_s))


if __name__ == "__main__":
    main()
