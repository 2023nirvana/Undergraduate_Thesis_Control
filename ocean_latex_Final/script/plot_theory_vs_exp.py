"""plot_theory_vs_exp.py — 理论预测 vs 实验测量的定量比对图

生成 figure/phase2/fig_p2_theory_vs_exp.png（4 子图）：
  (a) T*  ~ 1 / wbar    一阶斜率 + 实测散点 + 95% CI 带
  (b) E*  ~ 1 + O(wbar^2)
  (c) crash tail ~ wbar^2
  (d) PPC envelope violation rate ~ exp(-c/wbar)

每子图：黑虚线为理论参考（按 thm:robust-lac 中常数 C_1, C_2, C_3 拟合），
彩色散点为各算法实测，阴影为 bootstrap 95% CI。

usage:
    python scripts/plot_theory_vs_exp.py \\
        --episodes results/p2_main/episodes.parquet \\
        --out figure/phase2/fig_p2_theory_vs_exp.png

生成后将 4-chapter4.tex 中 fig:p2-theory-vs-exp 的 \fbox 占位替换为
\includegraphics{phase2/fig_p2_theory_vs_exp.png}。
"""

# TODO(implementer):
#   1. read per-episode metrics, group by (algo, wbar).
#   2. fit C_1..C_3 by least-squares on log-log axes.
#   3. matplotlib 2x2 subplot, dashed theory line + scatter + CI shading.
#   4. save PNG at 300 dpi.

if __name__ == "__main__":
    raise NotImplementedError(
        "Skeleton only. Implement after main eval data is available."
    )
