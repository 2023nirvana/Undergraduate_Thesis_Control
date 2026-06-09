"""run_cvar_eval.py — 主表 episode 数据上的 CVaR_5% 后处理

本脚本不需要重新跑 episode，只读取主鲁棒性实验 (\bar w = 1, 2, 3) 已经保存
的 per-episode metrics（idu / crash / jain），按算法 \times \bar w 计算
CVaR_{5%}（idu 取 lower-tail，crash 取 upper-tail），写入
tables/p2_cvar.tex 占位表。

usage:
    python scripts/run_cvar_eval.py \\
        --episodes results/p2_main/episodes.parquet \\
        --alpha 0.05 \\
        --out tables/p2_cvar.tex

CVaR 定义：CVaR_alpha(X) = E[X | X <= VaR_alpha(X)] (lower) or
E[X | X >= VaR_{1-alpha}(X)] (upper)。
"""

# TODO(implementer):
#   1. load per-episode metrics (algo, wbar, seed, episode_id, idu, crash).
#   2. for each (algo, wbar): pool across seeds; compute the empirical
#      alpha-quantile; average tail.
#   3. render LaTeX table by string-substituting the TBD cells in
#      tables/p2_cvar.tex.

if __name__ == "__main__":
    raise NotImplementedError(
        "Skeleton only. Wire to the main eval result store."
    )
