"""Summarize deterministic evaluations using only the Python standard library."""

import csv
from itertools import groupby
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def groups(name, field, size):
    for key, rows in groupby(read(name), lambda row: int(row[field])):
        batch = list(rows)
        assert len(batch) == size
        yield key, batch


def arrived(rows):
    return sum(0 <= float(r["error_at_eta_m"]) <= 0.35 for r in rows)


def main():
    print("candidate  opponent  serve_score  receive_score")
    for row in read("scores.csv"):
        serve = int(row["serve_points"]) / int(row["serves"])
        receive = int(row["receive_points"]) / int(row["receives"])
        print(row["candidate"], row["opponent"], f"{serve:.1%}", f"{receive:.1%}")

    print("checkpoint  fast_arrived  arrived  hit  crossed  fell")
    for key, rows in groups("movement.csv", "checkpoint", 512):
        fast = [r for r in rows if float(r["required_mps"]) >= 1.5]
        counts = [sum(int(r[col]) for r in rows)
                  for col in ["legal_hit", "crossed", "fell"]]
        print(key, f"{arrived(fast)}/{len(fast)}", arrived(rows), *counts, sep="\t")

    print("update  zero  one  two  3+  max  mean  qualifying")
    for key, rows in groups("self-play.csv", "update", 64):
        hits = [int(r["legal_hits"]) for r in rows]
        good = [r for r in rows if int(r["legal_hits"]) >= 3
                and int(r["net_crossings"]) >= 2]
        print(key, *(hits.count(i) for i in range(3)), sum(h >= 3 for h in hits),
              max(hits), f"{sum(hits)/len(hits):.2f}", len(good), sep="\t")

    frames = read("rally9.csv")
    for field in ("hits", "nets"):
        times = [int(b["step"]) * 0.02 for a, b in zip(frames, frames[1:])
                 if int(b[field]) > int(a[field])]
        assert len(times) == int(frames[-1][field]) == 9
        print(field, " ".join(f"{t:.2f}s" for t in times))


if __name__ == "__main__":
    main()
