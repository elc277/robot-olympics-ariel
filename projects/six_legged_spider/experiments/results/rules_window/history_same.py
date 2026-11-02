"""Do two runs' searches match, number for number? (Every history.csv column but the wall clock.)
usage: history_same.py A/history.csv B/history.csv"""
import csv, sys
a, b = (list(csv.DictReader(open(p))) for p in sys.argv[1:3])
diff = [(x["generation"], k) for x, y in zip(a, b) for k in x if k != "seconds" and x[k] != y[k]]
print(f"rows {len(a)} {len(b)}; columns differing: {len(diff)}; first: {diff[:3]}")
