# Dev tooling only: per-kernel totals from an nsys report, split into graph-launched (decode) and eager (prefill).
# Usage: kern_sum.py REPORT [N] [STEPS]   (STEPS: divide graph totals by the number of decode steps)
import sqlite3, subprocess, sys
rep, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
db = rep.replace(".nsys-rep", ".sqlite")
subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, rep], capture_output=True)
c = sqlite3.connect(db)
q = """SELECT s.value, k.graphNodeId IS NOT NULL AS g, SUM(k.end-k.start), COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON s.id = k.shortName GROUP BY s.value, g ORDER BY 3 DESC"""
rows = c.execute(q).fetchall()
for g, title in ((1, f"graph (per step over {steps})"), (0, "eager")):
    sel = [r for r in rows if r[1] == g]
    tot = sum(r[2] for r in sel)
    print(f"== {title}: total {tot / 1e3 / (steps if g else 1):.1f} us")
    for r in sel[:n]:
        d = steps if g else 1
        print(f"{r[2] / 1e3 / d:9.1f} us {r[3] / d:7.1f} x {r[2] / r[3] / 1e3:7.2f} us  {r[0][:60]}")
