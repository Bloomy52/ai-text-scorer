"""Sample pre-2020 human web text from FineWeb (ODC-By) via HTTP range reads.

Pre-2020 crawls are used so the text cannot have been written by a modern LLM.
"""
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

OUT = Path(__file__).resolve().parent.parent / "data" / "fineweb"
DUMPS = ["CC-MAIN-2013-20", "CC-MAIN-2015-18", "CC-MAIN-2016-30",
         "CC-MAIN-2017-34", "CC-MAIN-2018-30", "CC-MAIN-2019-04"]
PER_DUMP = 8000

OUT.mkdir(parents=True, exist_ok=True)
fs = HfFileSystem()
rng = random.Random(7)
tables = []
for dump in DUMPS:
    path = f"datasets/HuggingFaceFW/fineweb/data/{dump}/000_00000.parquet"
    with fs.open(path, "rb", block_size=8 * 1024 * 1024) as fh:
        pf = pq.ParquetFile(fh)
        got = 0
        order = list(range(pf.num_row_groups))
        rng.shuffle(order)
        for g in order:
            t = pf.read_row_group(g, columns=["text", "url", "date", "language_score"])
            take = min(PER_DUMP - got, t.num_rows)
            idx = rng.sample(range(t.num_rows), take)
            tables.append(t.take(pa.array(idx)))
            got += take
            if got >= PER_DUMP:
                break
    print(dump, got, flush=True)
pq.write_table(pa.concat_tables(tables), OUT / "sample.parquet")
print("done")
