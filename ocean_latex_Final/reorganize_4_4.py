import re

with open('body/undergraduate/final/4-chapter4.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# Pattern parts
exp_setup = r"(\\subsubsection\{实验设置与主鲁棒性结果\}.*?)(?=\\subsubsection\{观测视角二)"
internal_diag = r"(\\subsubsection\{观测视角二：三个模块的内部诊断\}.*?)(?=\\subsubsection\{观测视角三)"
source_decomp = r"(\\subsubsection\{观测视角三：扰动源解耦与模块归因\}.*?)(?=\\subsubsection\{观测视角四)"
ood_tests = r"(\\subsubsection\{观测视角四：OOD、Pareto 与时变扰动\}.*?)(?=\\subsubsection\{指标分解)"
metric_decomp = r"(\\subsubsection\{指标分解：为什么不能只看 idu\}.*?)(?=\\subsubsection\{失败模式与诚实限制\})"
failure_mode = r"(\\subsubsection\{失败模式与诚实限制\}.*?)(?=\\subsubsection\{理论预测与实验测量的定量比对\})"
theory_cmp = r"(\\subsubsection\{理论预测与实验测量的定量比对\}.*?)(?=\\subsubsection\{超参数敏感性与调参原则\})"
hp_sens = r"(\\subsubsection\{超参数敏感性与调参原则\}.*?)(?=\\subsubsection\{超参敏感性扫描的设计\})"
hp_scan = r"(\\subsubsection\{超参敏感性扫描的设计\}.*?)(?=\\subsubsection\{统计可靠性与论文表格的解读边界\})"
stat_bnd = r"(\\subsubsection\{统计可靠性与论文表格的解读边界\}.*?)(?=\\subsection\{本章小结\})"

# Extract chunks
c_exp = re.search(exp_setup, text, re.DOTALL).group(1)
c_int = re.search(internal_diag, text, re.DOTALL).group(1)
c_src = re.search(source_decomp, text, re.DOTALL).group(1)
c_ood = re.search(ood_tests, text, re.DOTALL).group(1)
c_met = re.search(metric_decomp, text, re.DOTALL).group(1)
c_fail = re.search(failure_mode, text, re.DOTALL).group(1)
c_theo = re.search(theory_cmp, text, re.DOTALL).group(1)
c_hp1 = re.search(hp_sens, text, re.DOTALL).group(1)
c_hp2 = re.search(hp_scan, text, re.DOTALL).group(1)
c_stat = re.search(stat_bnd, text, re.DOTALL).group(1)

# Helper to remove subsubsection
def to_para(chunk, new_title):
    return re.sub(r"\\subsubsection\{.*?\}", r"\\paragraph{" + new_title + r"}", chunk, count=1)

# Modify titles
new_exp = re.sub(r"\\subsubsection\{.*?\}", r"\\subsubsection{系统级整体鲁棒性能}\n\n\\paragraph{实验环境与整体评估。}", c_exp, count=1)
new_ood = to_para(c_ood, "极限测试：OOD泛化与时变扰动。")
new_int = re.sub(r"\\subsubsection\{.*?\}", r"\\subsubsection{模块机制提取与归因验证}\n\n\\paragraph{模块内部状态诊断。}", c_int, count=1)
new_src = to_para(c_src, "扰动源解耦与归因。")
new_theo = to_para(c_theo, "理论预言的定量实测比对。")
new_met = re.sub(r"\\subsubsection\{.*?\}", r"\\subsubsection{工程局限性与综合探讨}\n\n\\paragraph{多维指标权衡。}", c_met, count=1)
new_fail = to_para(c_fail, "典型失败模式。")
# Remove the duplicated header from hp2 and just merge
new_hp = to_para(c_hp1, "超参数敏感规律。") + "\n\n" + c_hp2.replace("\\subsubsection{超参敏感性扫描的设计}", "\\noindent\\textbf{敏感性扫描实验}\\quad ")
new_stat = to_para(c_stat, "统计误差与解读边界。")

# Reassemble
old_full = c_exp + c_int + c_src + c_ood + c_met + c_fail + c_theo + c_hp1 + c_hp2 + c_stat
new_full = new_exp + new_ood + "\n\n" + new_int + new_src + new_theo + "\n\n" + new_met + new_fail + new_hp + new_stat

text = text.replace(old_full, new_full)

with open('body/undergraduate/final/4-chapter4.tex', 'w', encoding='utf-8') as f:
    f.write(text)
print("Done!")
