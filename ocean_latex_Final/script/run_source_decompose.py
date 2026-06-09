"""run_source_decompose.py — 扰动源解耦扫描

固定 \bar w = 1, 2, 3，分别只开启 action / observation / current 单一通道扰动，
评估 LAC-Robust 各模块开关组合 + SAC，输出
tables/p2_source_decompose.tex 的 LaTeX 占位表所需数据。

usage:
    python scripts/run_source_decompose.py \\
        --algos lac_no,lac_ealf,lac_ppc,lac_blf,lac_full,sac \\
        --wbars 1.0 2.0 3.0 \\
        --channels act obs cur \\
        --seeds 0 1 2 \\
        --out results/p2_source_decompose.json

This script reuses the env perturbation knob defined in
phase2_robust/env/ocean_env.py (set wbar_action / wbar_obs / wbar_current
independently). After running, regenerate the LaTeX table via
scripts/render_p2_source_decompose.py (writes tables/p2_source_decompose.tex).
"""

# TODO(implementer):
#   1. argparse the algo / wbar / channel / seed grid
#   2. for each (algo, wbar, channel, seed): instantiate env with only the
#      requested perturbation channel active; load checkpoint; run N eval
#      episodes; collect (idu, crash, jain).
#   3. aggregate mean/std across seeds, dump JSON.
#   4. a separate render_*.py converts JSON -> the TBD cells in
#      tables/p2_source_decompose.tex.

if __name__ == "__main__":
    raise NotImplementedError(
        "Skeleton only. Implement the eval loop using phase2_robust/env."
    )
