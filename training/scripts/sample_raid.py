"""Stream RAID's train.csv (11 GB) and keep only the rows prepare.py uses.

Reads the CSV on stdin (download.sh pipes it straight from Hugging Face, so the
full file never touches disk) and writes the sample to the path given.

Rows are kept by a hash of their RAID id, so the sample is the same on every
run and does not depend on read order. Standard library only.

  every clean human text           (the scarce class)
  5.5%  of clean AI texts
  2.2%  of attacked human texts
  0.18% of attacked AI texts
"""
import csv
import hashlib
import io
import os
import sys

RATES = {  # (is_human, is_attacked) -> share kept
    (True, False): 1.0,
    (False, False): 0.055,
    (True, True): 0.022,
    (False, True): 0.0018,
}
COLUMNS = ["id", "source_id", "model", "attack", "domain", "generation"]


def share(row_id: str) -> float:
    d = hashlib.blake2b(("raid|" + row_id).encode(), digest_size=8).digest()
    return int.from_bytes(d, "big") / 2**64


def main(out_path: str) -> None:
    csv.field_size_limit(sys.maxsize)
    src = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", newline="")
    tmp = out_path + ".part"
    seen = kept = 0
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(COLUMNS)
        for row in csv.DictReader(src):
            seen += 1
            rate = RATES[(row["model"] == "human", row["attack"] != "none")]
            if rate >= 1 or share(row["id"]) < rate:
                out.writerow([row[c] for c in COLUMNS])
                kept += 1
            if seen % 1_000_000 == 0:
                print(f"  raid rows scanned {seen:,}, kept {kept:,}", flush=True)
    os.replace(tmp, out_path)
    print(f"  raid: kept {kept:,} of {seen:,} rows", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
