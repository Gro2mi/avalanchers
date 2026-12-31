"""Run-to-run noise from the particle placement (avaWog).

Runs the avaWog case of the convergence tests (run_ppc_convergence_test.py)
with the default N_ppc = 4 and CFL 0.8 and changes only the seed of the
random particle positions (``particle_seed``). On the integer-atomic grid a
run with a fixed seed repeats bit for bit, so the spread across the seeds is
the run-to-run noise of the particle placement.

Every run is compared with the first seed by the relative L2 difference of
the peak flow thickness and peak velocity fields and the IoU of the affected
area (peak flow thickness >= 0.25 m and peak velocity >= 1 m/s, release cells excluded). The spread of the
center-of-mass travel angle and travel length is their standard deviation
across the seeds. Each seed is also run twice to confirm that a fixed seed
repeats exactly.

Outputs go to verification/outputs/placement_noise_test/: CSV of the runs and
a summary (console and summary.txt).

Usage:
    python verification/run_placement_noise_test.py
    python verification/run_placement_noise_test.py --seeds 5
"""

import argparse
import csv
import pathlib

import numpy as np
from run_ppc_convergence_test import OUT_DIR as PPC_OUT_DIR
from run_ppc_convergence_test import SETTINGS, iou, rel_l2, run

OUT_DIR = PPC_OUT_DIR.parent / "placement_noise_test"
CFG = {
    "ppc": 4,
    "seeds": 10,
    "first_seed": 42,  # DEFAULT_PARTICLE_SEED, the seed of all other tests
    "affected_threshold": (0.25, 1.0),  # m and m/s, footprint as in the calibration
}


def footprint(r, threshold):
    """Cells whose peak flow thickness and peak velocity both reach the
    thresholds (h_th, u_th), as in the calibration footprint."""
    h_th, u_th = threshold
    return (r["pft"] >= h_th) & (r["pfv"] >= u_th)


def compare(r, ref, threshold):
    return {
        "l2_pft": rel_l2(r["pft"], ref["pft"]),
        "l2_pfv": rel_l2(r["pfv"], ref["pfv"]),
        "iou": iou(
            footprint(r, threshold) & ~r["release"],
            footprint(ref, threshold) & ~ref["release"],
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=CFG["seeds"])
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    settings = dict(
        SETTINGS, released_particles_per_cell=CFG["ppc"], integer_atomics=True
    )
    seeds = [CFG["first_seed"] + i for i in range(args.seeds)]
    print(
        f"=== Placement noise: avaWog, N_ppc = {CFG['ppc']}, CFL {settings['cfl']}, "
        f"seeds {seeds[0]}..{seeds[-1]} ==="
    )
    results, repeat_identical = [], []
    for seed in seeds:
        first = run(dict(settings, particle_seed=seed))
        again = run(dict(settings, particle_seed=seed))
        identical = (
            np.array_equal(first["pft"], again["pft"])
            and np.array_equal(first["pfv"], again["pfv"])
            and first["travel_angle"] == again["travel_angle"]
        )
        repeat_identical.append(identical)
        first["seed"] = seed
        results.append(first)
        print(
            f"seed {seed}: alpha {first['travel_angle']:.3f} deg, "
            f"s_3D {first['travel_length_3d']:.1f} m, {first['steps']} steps, "
            f"repeat identical: {identical}"
        )

    ref = results[0]
    thr = CFG["affected_threshold"]
    rows = []
    for r in results:
        row = {
            "seed": r["seed"],
            "steps": r["steps"],
            "travel_angle": r["travel_angle"],
            "travel_length_3d": r["travel_length_3d"],
        }
        row.update(
            compare(r, ref, thr)
            if r is not ref
            else {"l2_pft": 0.0, "l2_pfv": 0.0, "iou": 1.0}
        )
        rows.append(row)

    others = rows[1:]
    alpha = np.array([r["travel_angle"] for r in rows])
    s3d = np.array([r["travel_length_3d"] for r in rows])
    lines = [
        f"seeds: {len(rows)} (N_ppc = {CFG['ppc']}, CFL {settings['cfl']})",
        (f"fixed seed repeats bit for bit: {all(repeat_identical)} "
        f"({sum(repeat_identical)}/{len(repeat_identical)})"),
        "against the first seed (median, max over the other seeds):",
        (f"  L2 h_max  {np.median([r['l2_pft'] for r in others]):.4f}, "
        f"{max(r['l2_pft'] for r in others):.4f}"),
        (f"  L2 v_max  {np.median([r['l2_pfv'] for r in others]):.4f}, "
        f"{max(r['l2_pfv'] for r in others):.4f}"),
        (f"  IoU       {np.median([r['iou'] for r in others]):.4f}, "
        f"min {min(r['iou'] for r in others):.4f}"),
        (f"travel angle: mean {alpha.mean():.3f} deg, std {alpha.std(ddof=1):.4f} deg, "
        f"range {alpha.max() - alpha.min():.4f} deg"),
        (f"travel length s_3D: mean {s3d.mean():.1f} m, std {s3d.std(ddof=1):.2f} m, "
        f"range {s3d.max() - s3d.min():.2f} m"),
    ]
    print()
    print("\n".join(lines))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "placement_noise.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.txt").write_text("\n".join(lines) + "\n")

    ok = all(repeat_identical) and any(r["l2_pft"] > 0 for r in others)
    print(
        f"{'PASS' if ok else 'FAIL'}: a fixed seed repeats exactly and other seeds differ"
    )
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
