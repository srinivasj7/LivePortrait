# coding: utf-8

"""
Aggregate a single global mean/std over the keypoint sequences produced by
process_data_HEAD.py across one or more output folders.

Each per-folder run writes its own `statistic.pt`; when you process a dataset in
shards (e.g. one folder per subject via parallel_process.sh) you usually want one
global statistic over every clip. This walks the output root, streams over every
`*.pt` keypoint tensor (shape [num_frames, 63]), and writes `<root>/statistic.pt`
as {"mean": tensor(63,), "std": tensor(63,)}.

Usage:
    python aggregate_statistics.py <output_root> [--out <path>]
"""

import argparse
import os.path as osp
from pathlib import Path

import torch
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser(description="Compute global mean/std over all keypoint .pt files.")
    ap.add_argument("root", help="Output root containing <...>/kp_sequences/*.pt files.")
    ap.add_argument("--out", default=None, help="Where to write statistic.pt (default: <root>/statistic.pt).")
    args = ap.parse_args()

    root = Path(args.root)
    out_path = args.out or str(root / "statistic.pt")

    # collect every keypoint tensor, excluding any existing statistic.pt files
    pt_files = [p for p in root.rglob("*.pt") if p.name != "statistic.pt"]
    if not pt_files:
        raise SystemExit(f"No keypoint .pt files found under {root}")
    print(f"Aggregating over {len(pt_files)} keypoint file(s)...")

    stat_sum = None
    stat_sumsq = None
    count = 0
    skipped = 0

    for p in tqdm(pt_files, desc="Aggregating"):
        try:
            t = torch.load(str(p), map_location="cpu", weights_only=True)
            kp = t.reshape(t.shape[0], -1).double()  # [frames, 63]
        except Exception as e:
            skipped += 1
            print(f"skip {p}: {e}")
            continue

        if stat_sum is None:
            stat_sum = torch.zeros(kp.shape[1], dtype=torch.float64)
            stat_sumsq = torch.zeros(kp.shape[1], dtype=torch.float64)
        stat_sum += kp.sum(dim=0)
        stat_sumsq += (kp * kp).sum(dim=0)
        count += kp.shape[0]

    if count == 0:
        raise SystemExit("No valid frames found; nothing written.")

    mean = stat_sum / count
    var = (stat_sumsq / count) - mean * mean
    std = var.clamp_min(0).sqrt()

    torch.save({"mean": mean.float(), "std": std.float()}, out_path)
    print(f"Wrote {out_path}  (frames={count}, files={len(pt_files) - skipped}, skipped={skipped})")
    print(f"  mean[:5] = {mean[:5].tolist()}")
    print(f"  std[:5]  = {std[:5].tolist()}")


if __name__ == "__main__":
    main()
