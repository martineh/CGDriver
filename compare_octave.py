#!/usr/bin/env python3
"""
compare_octave.py -- Compare the results of the C backends with Octave.

    python3 compare_octave.py OCTAVE_LOG C_CSV [--backends ref,avx512] [--csv OUT]

OCTAVE_LOG  output of Octave's All_tests.m (or octave/All_tests_list.m):
            the lines "Case <id> | <solver>: | iter | relerr | relres | cost |"
C_CSV       the CSV of make bench / All_tests --csv (same matrices)

For every matrix and solver that both ran, it prints the iterations of
Octave and of each backend, and the relative residual, with a mark:

  =   same iterations, and relerr and relres equal to the 3 digits that
      Octave prints (the ref backend should give = everywhere)
  ~   iterations within max(2, 5 %) of Octave's: the expected result for a
      vectorized backend, whose FMA and summation order change the last bits
  !!  more different than that: worth a look

Matrices are matched by their id (the collection id, or for a local file
the id in its header or its position in the list, in both programs).
"""
import argparse
import csv
import re
import signal
import sys
from collections import OrderedDict

OCT_LINE = re.compile(
    r"Case\s+(\d+)\s*\|\s*(CG-[^:|]+?):?\s*\|\s*(\d+)(?:\s+(\d+))?\s*\|"
    r"\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|")


def num(s):
    try:
        return float(s.strip())
    except ValueError:
        return float("nan")


def fmt3(v):
    """As Octave prints it: 3 significant digits"""
    return "%.2e" % v


def read_octave(path):
    res = OrderedDict()
    with open(path, errors="replace") as f:
        for line in f:
            m = OCT_LINE.search(line)
            if not m:
                continue
            mid, solver, it, inner, e, r, c = m.groups()
            res[(int(mid), solver.strip())] = {
                "iter": int(it), "inner": int(inner) if inner else None,
                "relerr": e.strip(), "relres": r.strip(), "cost": c.strip()}
    return res


def read_c(path, backends):
    res, names, seen = {}, {}, []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            b = row["backend"]
            if backends and b not in backends:
                continue
            if b not in seen:
                seen.append(b)
            mid = int(row["id"])
            names[mid] = row["matrix"].split("/")[-1]
            res[(mid, row["solver"], b)] = {
                "iter": int(row["iter"]),
                "inner": int(row["inner_iter"]) if row["solver"].startswith("CG-MP") else None,
                "relerr": fmt3(num(row["relerr"])), "relres": fmt3(num(row["relres"])),
                "breakdown": row["breakdown"] == "1"}
    return res, names, seen


def total_iters(r):
    return r["inner"] if r["inner"] is not None else r["iter"]


def mark(o, c):
    same_it = (o["iter"], o["inner"]) == (c["iter"], c["inner"])
    if same_it and o["relerr"] == c["relerr"] and o["relres"] == c["relres"]:
        return "="
    a, b = total_iters(o), total_iters(c)
    if abs(a - b) <= max(2, 0.05 * a):
        return "~"
    return "!!"


def its(r):
    return "%d/%d" % (r["iter"], r["inner"]) if r["inner"] is not None else str(r["iter"])


def main():
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)      # quiet when piped to head
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("octave_log")
    ap.add_argument("c_csv")
    ap.add_argument("--backends", default="", help="e.g. ref,avx512 (default: all in the CSV)")
    ap.add_argument("--csv", default="", help="also write the comparison to this CSV")
    a = ap.parse_args()

    backends = [b for b in re.split(r"[,\s]+", a.backends) if b]
    octv = read_octave(a.octave_log)
    cres, names, seen = read_c(a.c_csv, backends)
    if not octv:
        sys.exit("no 'Case ... | CG-...' lines in %s" % a.octave_log)
    if not cres:
        sys.exit("no rows in %s for those backends" % a.c_csv)

    count = {b: {"=": 0, "~": 0, "!!": 0} for b in seen}
    rows = []
    w = max([6] + [len(n) for n in names.values()])
    head = "%-*s  %-14s %9s %9s" % (w, "matrix", "solver", "octave", "relres")
    for b in seen:
        head += "  | %9s %9s   " % (b, "relres")
    print(head)
    last = None
    for (mid, solver), o in octv.items():
        if not any((mid, solver, b) in cres for b in seen):
            continue
        name = names.get(mid, str(mid))
        line = "%-*s  %-14s %9s %9s" % (w, name if mid != last else "", solver, its(o), o["relres"])
        last = mid
        out = [mid, name, solver, its(o), o["relerr"], o["relres"]]
        for b in seen:
            c = cres.get((mid, solver, b))
            if c is None:
                line += "  | %9s %9s   " % ("-", "-")
                out += ["", "", "", ""]
                continue
            k = mark(o, c)
            count[b][k] += 1
            line += "  | %9s %9s %-2s" % (its(c) + ("!" if c["breakdown"] else ""), c["relres"], k)
            out += [its(c), c["relerr"], c["relres"], k]
        print(line)
        rows.append(out)

    print("\n= same as Octave   ~ iterations within max(2, 5%)   !! more different")
    for b in seen:
        n = sum(count[b].values())
        print("%-6s  %4d compared:  = %4d   ~ %4d   !! %4d"
              % (b, n, count[b]["="], count[b]["~"], count[b]["!!"]))

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.writer(f)
            hdr = ["id", "matrix", "solver", "octave_iter", "octave_relerr", "octave_relres"]
            for b in seen:
                hdr += [b + "_iter", b + "_relerr", b + "_relres", b + "_mark"]
            wr.writerow(hdr)
            wr.writerows(rows)


if __name__ == "__main__":
    main()
