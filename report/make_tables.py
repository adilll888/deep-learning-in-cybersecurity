"""
Generate LaTeX tables for the report directly from results/*.csv, so every
number in the report is exactly the number produced by the notebook.
Run from the repository root:  python report/make_tables.py
"""
import json
import os

import pandas as pd

R = "results"
OUT = "report/tables"
os.makedirs(OUT, exist_ok=True)


def esc(s):
    """Escape LaTeX special characters in a cell."""
    return (str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
            .replace("_", "\\_").replace("#", "\\#").replace("±", "$\\pm$").replace("∩", "$\\cap$"))


def write(name, df, colfmt, index=True, size="\\small"):
    """Write a booktabs tabular (without the table float) to report/tables/<name>.tex."""
    cols = ([df.index.name or ""] if index else []) + list(df.columns)
    lines = [size, f"\\begin{{tabular}}{{{colfmt}}}", "\\toprule",
             " & ".join(f"\\textbf{{{esc(c)}}}" for c in cols) + " \\\\", "\\midrule"]
    for idx, row in df.iterrows():
        cells = ([esc(idx)] if index else []) + [esc(v) for v in row.values]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(f"{OUT}/{name}.tex", "w").write("\n".join(lines) + "\n")


fmt_int = lambda x: f"{int(x):,}"

# A1 class counts
cc = pd.read_csv(f"{R}/A1_class_counts.csv", index_col=0)
cc = cc.drop(columns=["Share %"]).astype(int).map(fmt_int).assign(**{"Share \\%": pd.read_csv(f"{R}/A1_class_counts.csv", index_col=0)["Share %"].map(lambda v: f"{v:.4f}")})
cc.index.name = "Class"
write("A1_class_counts", cc, "lrrrrrrr", size="\\scriptsize")

# A2 quality
q = pd.read_csv(f"{R}/A2_quality.csv")
q["Value"] = q["Value"].map(fmt_int)
write("A2_quality", q, "lr", index=False)

# A4 overlap
ov = pd.read_csv(f"{R}/A4_overlap.csv").set_index("key")
ov.index.name = "Key"
write("A4_overlap", ov.map(fmt_int), "lrrr")

# A4 class shift
cs = pd.read_csv(f"{R}/A4_class_shift.csv", index_col=0)
cs_out = pd.DataFrame({
    "Train": cs["train"].map(fmt_int), "Val": cs["val"].map(fmt_int), "Test": cs["test"].map(fmt_int),
    "Train %": cs["train %"].map(lambda v: f"{v:.3f}"), "Val %": cs["val %"].map(lambda v: f"{v:.3f}"),
    "Test %": cs["test %"].map(lambda v: f"{v:.3f}")})
cs_out.index.name = "Class"
write("A4_class_shift", cs_out, "lrrrrrr", size="\\footnotesize")

# A5 dropped features
fd = pd.read_csv(f"{R}/A5_feature_decisions.csv")
drop = fd[fd.Decision == "dropped"][["Feature", "Reason"]]
write("A5_dropped", drop, "ll", index=False, size="\\footnotesize")
kept = fd[fd.Decision == "retained"]["Feature"].tolist()
open(f"{OUT}/A5_kept.tex", "w").write(", ".join(f"\\texttt{{{esc(k)}}}" for k in kept) + "\n")

# A5 fingerprint
fp = pd.read_csv(f"{R}/A5_init_win_fingerprint.csv", index_col=0)
fp.columns = ["Init\\_Win\\_bytes\\_forward (top value, share)", "Init\\_Win\\_bytes\\_backward (top value, share)"]
fp.index.name = "Class"
lines = ["\\footnotesize", "\\begin{tabular}{lrr}", "\\toprule",
         "\\textbf{Class} & \\textbf{Init\\_Win\\_bytes\\_forward} & \\textbf{Init\\_Win\\_bytes\\_backward} \\\\",
         "\\midrule"]
for idx, row in fp.iterrows():
    lines.append(f"{esc(idx)} & {esc(row.iloc[0])} & {esc(row.iloc[1])} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/A5_fingerprint.tex", "w").write("\n".join(lines) + "\n")

# A6 ablation
ab = pd.read_csv(f"{R}/A6_fingerprint_ablation.csv", index_col=0).map(lambda v: f"{v:.4f}")
ab.index.name = "Feature set (same HGB model)"
write("A6_ablation", ab, "lrr")

# B tuning
b1 = pd.read_csv(f"{R}/B1_logreg_tuning.csv")
b1 = pd.DataFrame({"C": b1["C"].map(lambda v: f"{v:g}"), "Val PR-AUC": b1["val PR-AUC"].map(lambda v: f"{v:.5f}"),
                   "Fit time (s)": b1["fit s"].map(lambda v: f"{v:.1f}")})
write("B1_logreg", b1, "rrr", index=False)
b2 = pd.read_csv(f"{R}/B2_hgb_tuning.csv")
b2 = pd.DataFrame({"max\\_depth": b2["max_depth"], "learning\\_rate": b2["learning_rate"],
                   "min\\_samples\\_leaf": b2["min_samples_leaf"],
                   "Val PR-AUC": b2["val PR-AUC"].map(lambda v: f"{v:.5f}"),
                   "Fit time (s)": b2["fit s"].map(lambda v: f"{v:.1f}")})
lines = ["\\small", "\\begin{tabular}{rrrrr}", "\\toprule",
         " & ".join(f"\\textbf{{{c}}}" for c in b2.columns) + " \\\\", "\\midrule"]
lines += [" & ".join(str(v) for v in r) + " \\\\" for r in b2.values]
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/B2_hgb.tex", "w").write("\n".join(lines) + "\n")

b3 = pd.read_csv(f"{R}/B3_cost.csv", index_col=0)
b3.columns = ["Train time (s)", "Inference (ms / 1,000 flows)"]
b3 = b3.map(lambda v: f"{v:.3f}" if v < 1 else f"{v:.1f}")
b3.index.name = "Model"
write("B3_cost", b3, "lrr")

# C2 MLP tuning
c2 = pd.read_csv(f"{R}/C2_mlp_tuning.csv")
c2 = pd.DataFrame({"Loss": c2["loss"].map({"weighted_bce": "weighted BCE", "focal": "focal"}),
                   "lr": c2["lr"].map(lambda v: f"{v:g}"), "weight decay": c2["weight_decay"].map(lambda v: f"{v:g}"),
                   "Val PR-AUC": c2["best val PR-AUC"].map(lambda v: f"{v:.5f}"),
                   "Best epoch": c2["best epoch"], "Time (s)": c2["seconds"].map(lambda v: f"{v:.0f}")})
write("C2_mlp", c2, "lrrrrr", index=False)

# C4 threshold vs naive
c4 = pd.read_csv(f"{R}/C4_threshold_vs_naive.csv", index_col=0)
c4_out = pd.DataFrame({"Precision": c4["Precision"].map(lambda v: f"{v:.4f}"),
                       "Recall": c4["Recall"].map(lambda v: f"{v:.4f}"),
                       "Macro F1": c4["Macro F1"].map(lambda v: f"{v:.4f}"),
                       "FPR": c4["FPR"].map(lambda v: f"{v * 100:.3f}\\%"),
                       "FP": c4["FP"].map(fmt_int), "FN": c4["FN"].map(fmt_int)})
c4_out.index = ["Validation-selected", "Naive 0.5"]
c4_out.index.name = "Threshold"
lines = ["\\small", "\\begin{tabular}{lrrrrrr}", "\\toprule",
         "\\textbf{Threshold} & " + " & ".join(f"\\textbf{{{c}}}" for c in c4_out.columns) + " \\\\", "\\midrule"]
for idx, row in c4_out.iterrows():
    lines.append(esc(idx) + " & " + " & ".join(row.values) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/C4_threshold.tex", "w").write("\n".join(lines) + "\n")

# D1 benchmark (two parts so it fits A4 width)
d1 = pd.read_csv(f"{R}/D1_benchmark.csv", index_col=0)
d1.index = ["Logistic Regression", "HistGradientBoosting", "Residual MLP"]
d1.index.name = "Model"
write("D1_quality", d1[["PR-AUC", "Precision", "Recall", "Macro F1", "Weighted F1", "FPR"]], "lrrrrrr",
      size="\\footnotesize")
cost = d1[["Train time (s)", "Inference (ms / 1k flows, CPU)", "Trainable params"]].copy()
cost.columns = ["Train time (s)", "Inference (ms / 1,000 flows, CPU)", "Trainable parameters"]
write("D1_cost", cost, "lrrr")

# D2 shift summary
d2 = pd.read_csv(f"{R}/D2_shift_summary.csv", header=[0, 1], index_col=0)
rows = []
for m in d2.index:
    for metric in ["PR-AUC", "Recall", "Precision", "Macro F1", "FPR"]:
        pass
d2_out = pd.DataFrame(index=["Logistic Regression", "HistGradientBoosting", "Residual MLP"])
for metric in ["PR-AUC", "Recall", "Macro F1", "FPR"]:
    t = d2[("Test", metric)].values
    f = d2[("Friday (shift)", metric)].values
    if metric == "FPR":
        d2_out[f"{metric} test / Friday"] = [f"{a * 100:.2f}\\% / {b * 100:.2f}\\%" for a, b in zip(t, f)]
    else:
        d2_out[f"{metric} test / Friday"] = [f"{a:.3f} / {b:.3f} ({b - a:+.3f})" for a, b in zip(t, f)]
d2_out.index.name = "Model"
lines = ["\\footnotesize", "\\begin{tabular}{lrrrr}", "\\toprule",
         "\\textbf{Model} & " + " & ".join(f"\\textbf{{{c}}}" for c in d2_out.columns) + " \\\\", "\\midrule"]
for idx, row in d2_out.iterrows():
    lines.append(esc(idx) + " & " + " & ".join(row.values) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/D2_shift.tex", "w").write("\n".join(lines) + "\n")

# D3 per-class test recall
d3 = pd.read_csv(f"{R}/D3_test_recall_by_class.csv", index_col=0).sort_values("support")
d3_out = pd.DataFrame({"Support": d3["support"].map(fmt_int),
                       "LogReg": d3["LogReg"].map(lambda v: f"{v:.3f}"),
                       "HGB": d3["HGB"].map(lambda v: f"{v:.3f}"),
                       "MLP": d3["MLP"].map(lambda v: f"{v:.3f}")})
d3_out.index = [f"{i} (specificity)" if i == "BENIGN" else i for i in d3_out.index]
d3_out.index.name = "Class (test)"
write("D3_recall", d3_out, "lrrrr", size="\\footnotesize")

# D3 case tables
for name in ["case1_profile", "case2_profile"]:
    t = pd.read_csv(f"{R}/D3_{name}.csv", index_col=0).map(lambda v: f"{v:+.2f}")
    t.index.name = "Feature (standardised median)"
    write(f"D3_{name}", t, "l" + "r" * t.shape[1], size="\\footnotesize")
dis = pd.read_csv(f"{R}/D3_case3_disagreement.csv", index_col=0)
dis.index.name = "True class"
write("D3_case3_dis", dis.map(fmt_int), "lrr", size="\\footnotesize")
kp = pd.read_csv(f"{R}/D3_case3_knn_purity.csv", index_col=0)
kp.columns = ["Attack share among 25 nearest train neighbours"]
kp.index.name = "Group of test flows"
write("D3_case3_knn", kp.map(lambda v: f"{v:.3f}"), "lr", size="\\footnotesize")

print("tables written:", sorted(os.listdir(OUT)))
