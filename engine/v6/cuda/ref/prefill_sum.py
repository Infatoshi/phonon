# Dev tooling only: kernel breakdown of the last eager run (the rep1 suffix prefill) in an nsys sqlite export.
import sqlite3, sys
c = sqlite3.connect(sys.argv[1])
ks = c.execute("""SELECT k.start, k.end, k.graphNodeId IS NOT NULL, s.value, k.gridX, k.gridY FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON s.id = k.shortName ORDER BY k.start""").fetchall()
# last eager block that is followed by graph kernels
i = len(ks) - 1
while i >= 0 and ks[i][2]: i -= 1
end = i
while i >= 0 and not ks[i][2]: i -= 1
run = ks[i + 1:end + 1]
wall = (run[-1][1] - run[0][0]) / 1e3
agg = {}
for k in run:
    key = k[3]
    t = agg.setdefault(key, [0, 0])
    t[0] += k[1] - k[0]; t[1] += 1
busy = sum(v[0] for v in agg.values()) / 1e3
print(f"kernels {len(run)}  wall {wall:.0f} us  busy {busy:.0f} us")
for k, v in sorted(agg.items(), key=lambda x: -x[1][0])[:16]:
    print(f"{v[0] / 1e3:9.0f} us {v[1]:5d} x {v[0] / v[1] / 1e3:8.1f} us  {k[:60]}")
