"""
main.py: run any step of Experiment 1 from the command line.

    python main.py prepare                         # 1. AndroidControl -> data/*.jsonl + screenshots
    python main.py subsets                         # 2. nested training subsets N = 100 ... 10k
    python main.py target                          # 3. T = Qwen3-VL 8B zero-shot on test
    python main.py train --model qwen3vl-2b --n 100 --seed 0    # 4. one LoRA run
    python main.py eval  --model qwen3vl-2b --n 100 --seed 0    # 5. test accuracy of that run
    python main.py eval  --model qwen3vl-2b        # (no --n = zero-shot, the N = 0 point)
    python main.py grid [--dry_run]                # 6. every job above, in order
    python main.py summarize                       # 7. table, plot, N* with bootstrap CI

Where the code for each step lives:
    config.py     all settings
    data.py       prepare, subsets, file helpers, screenshots
    actions.py    prompt, action format, parsing, scoring
    model.py      loading models, training batches, generation
    train.py      the training loop
    evaluate.py   test/validation scoring with bootstrap CIs
    summarize.py  table, plot, N*
"""

import argparse
import os
import subprocess
import sys

import config
from data import prepare, run_name, subsets
from evaluate import evaluate
from summarize import summarize
from train import train


def grid(dry_run):
    """Runs each job as a normal command line, so each one is easy to copy into a cluster script."""
    py = [sys.executable, os.path.abspath(__file__)]
    jobs = [(py + ["target"], os.path.join(config.RESULTS_DIR, run_name(config.TARGET_MODEL, 0, 0), "test_summary.json"))]
    for model in config.TRAINED_MODELS:
        jobs.append((py + ["eval", "--model", model], os.path.join(config.RESULTS_DIR, run_name(model, 0, 0), "test_summary.json")))
        for n in config.BUDGETS:
            for seed in config.SEEDS.get(n, [0]):
                name = run_name(model, n, seed)
                args = ["--model", model, "--n", str(n), "--seed", str(seed)]
                jobs.append((py + ["train"] + args, os.path.join(config.CHECKPOINT_DIR, name, "FINISHED")))
                jobs.append((py + ["eval"] + args, os.path.join(config.RESULTS_DIR, name, "test_summary.json")))

    for command, done_file in jobs:
        if os.path.exists(done_file):
            print("skip (done):", " ".join(command[2:]))
            continue
        print(">>>", " ".join(command))
        if not dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "subsets", "target", "train", "eval", "grid", "summarize"])
    parser.add_argument("--model", default="qwen3vl-2b")
    parser.add_argument("--n", type=int, default=0, help="data budget; 0 = zero-shot (eval only)")
    parser.add_argument("--seed", type=int, default=0, help="training seed")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--limit", type=int, default=None, help="eval only the first K items (smoke test)")
    parser.add_argument("--dry_run", action="store_true", help="grid: print commands only")
    args = parser.parse_args()

    if args.command == "prepare":
        prepare()
    elif args.command == "subsets":
        subsets()
    elif args.command == "target":
        evaluate(config.TARGET_MODEL, 0, 0, "test", args.limit)
    elif args.command == "train":
        train(args.model, args.n, args.seed, args.lr)
    elif args.command == "eval":
        evaluate(args.model, args.n, args.seed, args.split, args.limit, args.lr)
    elif args.command == "grid":
        grid(args.dry_run)
    elif args.command == "summarize":
        summarize()
