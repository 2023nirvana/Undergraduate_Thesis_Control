"""run_phase3_multiagent.py — 多 AUV 规模扩展 (M = 3, 4)

扩展第 5 章的 2-AUV 实验到 3-AUV 与 4-AUV，验证 CALF 在更大规模下的
连通性保持效果。固定 d_comm = 60 m, \bar w = 1，3 seed。

usage:
    python scripts/run_phase3_multiagent.py \\
        --M 3 4 \\
        --algos lac_robust lac_comm \\
        --d_comm 60 --wbar 1.0 \\
        --seeds 0 1 2 \\
        --out results/p3_multiagent.json

输出对应 tables/p3_multiagent.tex 中 M=3, M=4 的 TBD 列。
"""

# TODO(implementer):
#   1. extend phase3_comm/env/multi_auv_env.py to support M-agent dynamics
#      (existing version is hard-coded to M=2).
#   2. retrain LAC-Comm on M=3, 4; LAC-Robust baseline doesn't need retrain
#      if shared policy is used.
#   3. eval; record (idu, crash, lambda2_bar); render table.

if __name__ == "__main__":
    raise NotImplementedError(
        "Skeleton only. Requires multi-agent env extension to M>2."
    )
