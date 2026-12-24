"""Run the experiments of the paper and write the numbers of every figure and table to results/ as text files.

    python run_all.py                          # everything, full settings
    python run_all.py --quick                  # smoke test with small settings (not for reporting)
    python run_all.py --only rating severity   # selected parts
    python run_all.py --only severity --seizure-task binary --out results_binary
                                               # seizure vs. non-seizure instead of 5 classes
"""
import argparse
import importlib
import os
import time
from pathlib import Path

STEPS = {
    "rating": ("Figs. 5b, 6-8: rating models and SHAP", "experiments.rating_comparison"),
    "rating_robustness": ("Tables 5-6: EEHRP robustness", "experiments.rating_robustness"),
    "rating_latency": ("Fig. 9a: latency and MAE", "experiments.rating_latency"),
    "severity": ("Figs. 9b, 10, 11 and Tables 7-8: FVBSP", "experiments.severity"),
    "recommendation": ("Figs. 3-4, 5a and Table 4: CHR", "experiments.recommendation"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small settings for a fast smoke test")
    ap.add_argument("--only", nargs="+", choices=list(STEPS), help="run only these parts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seizure-task", choices=["5class", "binary"], default="5class")
    ap.add_argument("--out", help="output folder (default: results, or results_quick with --quick)")
    args = ap.parse_args()

    out = Path(args.out or ("results_quick" if args.quick else "results")).resolve()
    os.environ["IHRS_RESULTS"] = str(out)             # read by ihrs.config, so import it afterwards
    from ihrs.config import get_config
    from ihrs.export import write_summary
    from ihrs.utils import Timer, ensure_dirs, set_seed

    cfg = get_config(quick=args.quick)
    cfg.seed = args.seed
    cfg.severity.seizure_task = args.seizure_task
    ensure_dirs()
    t0 = time.time()
    for key in args.only or STEPS:
        label, module = STEPS[key]
        set_seed(cfg.seed)
        with Timer(f"{key}: {label}"):
            importlib.import_module(module).run(cfg)

    write_summary()
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. See {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
