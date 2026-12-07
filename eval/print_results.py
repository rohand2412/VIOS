"""Print a benchmark-score table across one or more result folders.

Usage: python eval/print_results.py <file_name> [<file_name> ...] [--loose]

Each <file_name> is a subdirectory of RESULTS_DIR. Rows are runs, columns are
benchmarks. For vsibench the printed score is the average of mean_acc and
mean_mra; everything else uses mean_acc. Missing entries print as "-".

--loose prints the tag-tolerant metrics (loose_acc/loose_mra) instead of the
strict ones.
"""
import argparse
import json
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from config import RESULTS_DIR


def score_for(bench, final_acc, loose=False):
    acc_key, mra_key = ("loose_acc", "loose_mra") if loose else ("mean_acc", "mean_mra")
    if bench == "vsibench":
        if final_acc.get(acc_key) is None or final_acc.get(mra_key) is None:
            return None
        return (final_acc[acc_key] + final_acc[mra_key]) / 2
    return final_acc.get(acc_key)


def collect(file_name, loose=False):
    run_dir = os.path.join(RESULTS_DIR, file_name)
    if not os.path.isdir(run_dir):
        sys.exit(f"not a directory: {run_dir}")
    suffix = f"_{file_name}_greedy_output.json"
    out = {}
    for fname in os.listdir(run_dir):
        if not (fname.startswith("eval_") and fname.endswith(suffix)):
            continue
        bench = fname[len("eval_"):-len(suffix)]
        with open(os.path.join(run_dir, fname)) as f:
            data = json.load(f)
        score = score_for(bench, data["final_acc"][0], loose=loose)
        if score is not None:
            out[bench] = score
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file_names", nargs="+")
    p.add_argument("--exclude", nargs="+", default=[],
                   help="benchmarks to exclude from the table")
    p.add_argument("--loose", action="store_true",
                   help="print tag-tolerant (loose) metrics instead of strict")
    args = p.parse_args()

    scores = {fn: collect(fn, loose=args.loose) for fn in args.file_names}
    for s in scores.values():
        for b in args.exclude:
            s.pop(b, None)
    benches = sorted({b for s in scores.values() for b in s})
    if not benches:
        sys.exit("no result files found")

    row_w = max(len(fn) for fn in args.file_names)
    col_w = max(6, max(len(b) for b in benches))

    header = " " * row_w + "  " + "  ".join(f"{b:>{col_w}}" for b in benches)
    print(header)
    for fn in args.file_names:
        cells = []
        for b in benches:
            v = scores[fn].get(b)
            cells.append(f"{v:>{col_w}.4f}" if v is not None else f"{'-':>{col_w}}")
        print(f"{fn:<{row_w}}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
