"""Build the exemplar pool for few-shot prompting.

Sources: Avelina/python-edu-cleaned (real short files that pass the
simplicity filter, max 600 tinypython_2k tokens so 4-8 fit a prompt) and
BertilBraun/TinyPython (one function each, its description put in as a
docstring; deduplicated by normalized code).

Usage: python build_pool.py PE_DIR TP_DIR OUT.parquet [--limit-files N]
"""
import glob
import json
import textwrap
import os
import sys
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
import simplepy  # noqa: E402


def _pe_file(fn):
    t = pq.read_table(fn, columns=["path", "text"])
    out, stats = [], {}
    for path, text in zip(t.column("path").to_pylist(), t.column("text").to_pylist()):
        ok, why, n = simplepy.check(text, max_tok=600)
        stats[why] = stats.get(why, 0) + 1
        if ok:
            out.append((text, os.path.basename(path), "pe", n, simplepy.norm_hash(text)))
    return out, stats


def _tp_code(r):
    code, desc = r["code"], (r["task_description"] or "").strip()
    lines = code.split("\n")
    if desc and lines and lines[0].startswith("def ") and '"""' not in code:
        dl = [w for para in desc.split("\n") for w in (textwrap.wrap(para, 80) or [""])]
        if len(dl) == 1:
            doc = ['    """' + dl[0] + '"""']
        else:
            doc = ['    """' + dl[0]] + ["    " + l if l else "" for l in dl[1:]] + ['    """']
        code = "\n".join([lines[0]] + doc + lines[1:])
    return code


def _tp_file(lines):
    out, stats = [], {}
    for ln in lines:
        r = json.loads(ln)
        code = _tp_code(r)
        ok, why, n = simplepy.check(code, min_tok=20, max_tok=600)
        stats[why] = stats.get(why, 0) + 1
        if ok:
            name = r["signature"].split("(")[0].replace("def ", "").strip() + ".py"
            out.append((code, name, "tp", n, simplepy.norm_hash(code)))
    return out, stats


def main():
    pe_dir, tp_dir, out = sys.argv[1:4]
    limit = int(sys.argv[sys.argv.index("--limit-files") + 1]) if "--limit-files" in sys.argv else None
    pe = sorted(glob.glob(f"{pe_dir}/**/*.parquet", recursive=True))[:limit]
    tp_files = sorted(glob.glob(f"{tp_dir}/**/*.jsonl", recursive=True))[:limit]
    tp = []
    for f in tp_files:
        with open(f) as fh:
            chunk = []
            for ln in fh:
                chunk.append(ln)
                if len(chunk) == 20000:
                    tp.append(chunk); chunk = []
            if chunk:
                tp.append(chunk)
    print("files", len(pe), len(tp), flush=True)
    rows, seen = [], set()
    with Pool(min(64, os.cpu_count())) as p:
        for fn_set, fn in ((pe, _pe_file), (tp, _tp_file)):
            agg = {}
            for res, st in p.imap_unordered(fn, fn_set):
                for k, v in st.items():
                    agg[k] = agg.get(k, 0) + v
                for r in res:
                    if r[4] not in seen:
                        seen.add(r[4])
                        rows.append(r)
            print(fn.__name__, agg, "pool so far", len(rows), flush=True)
    cols = list(zip(*rows))
    pq.write_table(pa.table({"text": list(cols[0]), "name": list(cols[1]), "src": list(cols[2]),
                             "ntok": list(cols[3]), "hash": list(cols[4])}), out)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
