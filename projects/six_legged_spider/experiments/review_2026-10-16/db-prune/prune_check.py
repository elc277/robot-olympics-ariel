import shutil, sqlite3, sys, time, os
from pathlib import Path
SRC = Path(sys.argv[1]); K = 8
dst = Path.cwd() / (SRC.parent.name + "__" + SRC.name)
shutil.copyfile(SRC, dst)
def top(con, G):
    return con.execute("SELECT genotype_, fitness_, time_of_birth FROM individual "
        "WHERE fitness_ IS NOT NULL AND time_of_birth <= ? ORDER BY fitness_ DESC LIMIT ?", (G, K)).fetchall()
def last(con):
    return con.execute("SELECT MAX(time_of_birth) FROM individual WHERE fitness_ IS NOT NULL").fetchone()[0]
con = sqlite3.connect(dst)
lo, hi = con.execute("SELECT MIN(time_of_birth), MAX(time_of_birth) FROM individual").fetchone()
gens = sorted(set([lo, lo+1, hi-1, hi] + list(range(lo, hi+1, max(1,(hi-lo)//40)))))
t=time.perf_counter(); before = {G: top(con, G) for G in gens}; q_before=(time.perf_counter()-t)/len(gens)
last_before = last(con); n_before = con.execute("SELECT COUNT(*) FROM individual").fetchone()[0]
size_before = dst.stat().st_size
con.execute("DELETE FROM individual WHERE id NOT IN (SELECT id FROM (SELECT id, ROW_NUMBER() OVER (PARTITION BY time_of_birth ORDER BY fitness_ DESC, id) rn FROM individual WHERE fitness_ IS NOT NULL) WHERE rn <= ?) AND fitness_ IS NOT NULL", (K,))
con.commit(); con.execute("VACUUM"); con.commit()
t=time.perf_counter(); after = {G: top(con, G) for G in gens}; q_after=(time.perf_counter()-t)/len(gens)
last_after = last(con); n_after = con.execute("SELECT COUNT(*) FROM individual").fetchone()[0]
size_after = dst.stat().st_size
same = all(sorted(before[G]) == sorted(after[G]) for G in gens)
same_order = all(before[G] == after[G] for G in gens)
print(f"{SRC}: gens {lo}-{hi}, checked {len(gens)} G values")
print(f"  rows {n_before} -> {n_after} ({n_before/n_after:.2f}x), bytes {size_before/1e6:.1f} MB -> {size_after/1e6:.1f} MB ({size_before/size_after:.2f}x)")
print(f"  top-{K} sets identical: {same}; identical order: {same_order}; MAX(time_of_birth) {last_before} -> {last_after}")
print(f"  query time per G: {q_before*1e3:.1f} ms -> {q_after*1e3:.1f} ms")
os.remove(dst)
