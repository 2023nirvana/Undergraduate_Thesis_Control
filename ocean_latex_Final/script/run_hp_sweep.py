"""run_hp_sweep.py — EALF/PPC/BLF 关键超参敏感性扫描

固定 \bar w = 2，2 seed，扫描:
  EALF kappa  in {0, 0.05, 0.1, 0.2, 0.5}  (PPC, BLF default)
  PPC  rho_inf in {0.05, 0.1, 0.2}         (EALF, BLF default)
  BLF  omega_b in {0.5, 1, 2, 5}           (EALF, PPC default)

写入 tables/p2_hp_sweep.tex 占位表。

usage:
    python scripts/run_hp_sweep.py \\
        --module ealf --grid 0 0.05 0.1 0.2 0.5 \\
        --wbar 2.0 --seeds 0 1 \\
        --out results/p2_hpsweep_ealf.json
"""

# TODO(implementer):
#   1. argparse module name + grid; load default config; override single key.
#   2. train (or fine-tune) per cell; eval; record (idu, crash) mean/std.
#   3. aggregate three modules' results, render LaTeX table.

if __name__ == "__main__":
    raise NotImplementedError(
        "Skeleton only. Reuse phase2_robust/configs/lac_robust.yaml."
    )
