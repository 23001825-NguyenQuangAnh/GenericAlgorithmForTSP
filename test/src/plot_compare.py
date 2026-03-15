import re
import pandas as pd
import matplotlib.pyplot as plt

def read_solutions(path="solutions.txt"):
    sol = {}
    pat = re.compile(r"^([A-Za-z0-9_]+)\s*:\s*([0-9]+)")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = pat.match(line)
            if not m:
                continue
            sol[m.group(1)] = int(m.group(2))
    return sol

sol = read_solutions("solutions.txt")
ga = pd.read_csv("ga_results.csv")

ga["sol_distance"] = ga["name"].map(sol)
df = ga.dropna(subset=["sol_distance"]).copy()

df["sol_distance"] = df["sol_distance"].astype(int)
df["gap_pct"] = (df["ga_distance"] - df["sol_distance"]) / df["sol_distance"] * 100.0
df = df.sort_values("gap_pct", ascending=False)

plt.figure(figsize=(14, 6))
plt.bar(df["name"], df["gap_pct"])
plt.xticks(rotation=90)
plt.ylabel("Gap (%)")
plt.title("GA vs Solutions (percentage gap)")
plt.tight_layout()
plt.savefig("gap_bar.png", dpi=200)

plt.figure(figsize=(6, 6))
plt.scatter(df["sol_distance"], df["ga_distance"], s=20)
mn = min(df["sol_distance"].min(), df["ga_distance"].min())
mx = max(df["sol_distance"].max(), df["ga_distance"].max())
plt.plot([mn, mx], [mn, mx])
plt.xlabel("Solution distance")
plt.ylabel("GA distance")
plt.title("GA vs Solutions")
plt.tight_layout()
plt.savefig("sol_vs_ga.png", dpi=200)

print("Saved: gap_bar.png, sol_vs_ga.png")
print(df[["name","sol_distance","ga_distance","gap_pct"]].to_string(index=False))