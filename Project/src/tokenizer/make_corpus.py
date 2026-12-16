import pyarrow.parquet as pq

source = "data/raw/train-00000-of-00001.parquet"
target = "data/raw/code_corpus.txt"
limit = 20_000_000
written = 0

table = pq.ParquetFile(source)

with open(target, "w", encoding="utf-8") as file:
    for batch in table.iter_batches(batch_size=1000, columns=["func_code_string"]):
        for code in batch.column(0).to_pylist():
            file.write(code + "\n\n")
            written += len(code)
        if written >= limit:
            break

print("Done. Characters saved:", written)