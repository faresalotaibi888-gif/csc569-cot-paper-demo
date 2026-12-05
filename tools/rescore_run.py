"""Re-score a finished run's saved results with the current scoring code and redraw its figures, without any
model calls. Usage: python tools/rescore_run.py <folder with expA/expB/expC results CSVs>
Used for run 2026-12-05_1211 after allowing sympy in the Python-tool sandbox and adding the
'direct answer showed working' measure."""
import os, re, sys
import matplotlib; matplotlib.use("Agg")
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "nb_source.py")).read()
p = re.split(r"^# %% \[(\w+)\]\n", src, flags=re.M)[1:]
CELLS = {t: b for t, b in zip(p[0::2], p[1::2]) if t != "markdown"}
os.chdir(sys.argv[1])
import json, time, random
ns = {"re": re, "os": os, "json": json, "time": time, "random": random, "save_part": lambda files, stage: print("  (figures written:", ", ".join(f for f in files if f.endswith(".png")), ")"),
      "N_GSM8K": 30, "NCA_DIR": "/nonexistent"}
exec(CELLS["core_show"], ns)
exec(CELLS["core_prompts"], ns)

# ---- Part A: add the new measure, rebuild the summary and figure ----
dfA = pd.read_csv("expA_results.csv")
dfA["direct_showed_working"] = dfA["out_tokens_direct"] > 5
ns["dfA"] = dfA
a = CELLS["core_expA"]
exec(a[a.index("def slice_summary"):a.index("gain_total =")], ns)
dfA.to_csv("expA_results.csv", index=False)
exec(CELLS["show_expA"], ns)

# ---- Part B: re-run the saved programs with the current sandbox (sympy now allowed) ----
dfB = pd.read_csv("expB_results.csv")
for i, r in dfB[dfB.setting == "Python tool"].iterrows():
    val, err = ns["run_program"](r.output)
    dfB.loc[i, ["pred", "tool_error", "correct"]] = [val, err, val is not None and abs(val - r.gold) < 1e-4]
dfB["correct"] = dfB["correct"].astype(bool)
dfB.to_csv("expB_results.csv", index=False)
ns["dfB"] = dfB
b = CELLS["core_expB"]
exec(b[b.index("ORDER_B ="):], ns)
exec(CELLS["show_expB"], ns)

# ---- Part C: redraw only ----
ns["summaryC"] = pd.read_csv("expC_summary.csv", index_col=0)
exec(CELLS["show_expC"], ns)
print(ns["summaryA"].to_string(), "\n\n", ns["summaryB"].to_string())
