"""One vLLM generation worker per GPU.

Builds few-shot prompts from the exemplar pool in Qwen2.5-Coder's repo
format (`<|file_sep|>name\\ncode` per file), ends each with a new file name,
samples n completions per prompt and stops at the next file separator. Kept
samples (finished, pass simplepy.check, not a copy of a pool exemplar, not
already seen by this worker) go to parquet shards in OUT/.

Prompt styles (picked per prompt, weights from --styles):
  pe  : 3-6 real short python-edu files, new name from another pe file
  tp  : 8-12 TinyPython functions, new name from another tp function
  mix : 2-3 pe files and 4-6 tp functions, either kind of name

Usage: CUDA_VISIBLE_DEVICES=i python worker.py --gpu i --pool pool.parquet
       --model DIR --out OUT [--hours H] [--prompts-per-call 1024] [--n 16]
"""
import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
import simplepy  # noqa: E402

SEP = "<|file_sep|>"


def filt(item):
    text, meta = item
    text = text.strip("\n")
    ok, why, n = simplepy.check(text)
    h = simplepy.norm_hash(text) if ok else None
    return ok, why, n, h, text, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", default=None, help="HF id recorded in the model column")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=1e9)
    ap.add_argument("--max-calls", type=int, default=10**9)
    ap.add_argument("--prompts-per-call", type=int, default=1024)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--styles", default="pe:0.5,tp:0.25,mix:0.25")
    ap.add_argument("--prompt-budget", type=int, default=2400, help="tinypython tokens of exemplars")
    ap.add_argument("--quant", default=None)
    ap.add_argument("--max-num-seqs", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed * 1000 + a.gpu)
    t = pq.read_table(a.pool).to_pydict()
    pe = [i for i, s in enumerate(t["src"]) if s == "pe"]
    tp = [i for i, s in enumerate(t["src"]) if s == "tp"]
    pool_hashes = set(t["hash"])
    texts, names, ntoks = t["text"], t["name"], t["ntok"]
    styles = [(s.split(":")[0], float(s.split(":")[1])) for s in a.styles.split(",")]
    print(f"pool pe={len(pe)} tp={len(tp)}", flush=True)

    def pick(idx, k, budget):
        out, used = [], 0
        for _ in range(k * 4):
            j = rng.choice(idx)
            if used + ntoks[j] > budget or j in out:
                continue
            out.append(j)
            used += ntoks[j]
            if len(out) == k:
                break
        return out

    def make_prompt():
        st = rng.choices([s for s, _ in styles], [w for _, w in styles])[0]
        if st == "pe":
            ex = pick(pe, rng.randint(3, 6), a.prompt_budget)
            name = names[rng.choice(pe)]
        elif st == "tp":
            ex = pick(tp, rng.randint(8, 12), a.prompt_budget)
            name = names[rng.choice(tp)]
        else:
            ex = pick(pe, rng.randint(2, 3), a.prompt_budget * 2 // 3) + pick(tp, rng.randint(4, 6), a.prompt_budget // 3)
            rng.shuffle(ex)
            name = names[rng.choice(pe if rng.random() < 0.5 else tp)]
        body = "".join(f"{SEP}{names[j]}\n{texts[j].strip(chr(10))}\n" for j in ex)
        return body + f"{SEP}{name}\n", {"style": st, "name": name}

    from vllm import LLM, SamplingParams
    mname = a.model_name or os.path.basename(a.model.rstrip("/"))
    llm = LLM(model=a.model, dtype="bfloat16", quantization=a.quant, gpu_memory_utilization=0.92,
              max_model_len=4096, max_num_seqs=a.max_num_seqs, enable_prefix_caching=True,
              seed=a.seed * 1000 + a.gpu)
    tk = llm.get_tokenizer()
    stop_ids = [tk.convert_tokens_to_ids(x) for x in (SEP, "<|repo_name|>", "<|endoftext|>", "<|fim_prefix|>")]
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens,
                        stop_token_ids=stop_ids, seed=None)

    seen = set()
    cpu = Pool(max(4, (os.cpu_count() or 32) // 8 - 2))
    pending = None
    t0 = time.time()
    shard = 0
    statsf = open(f"{a.out}/stats_gpu{a.gpu}.jsonl", "a")

    def drain(pending, shard, gen_tok, dt):
        res = pending.get()
        rows = {"text": [], "ntok": [], "style": [], "name": [], "hash": [], "model": []}
        why_c = {}
        for ok, why, n, h, text, meta in res:
            if ok and h in pool_hashes:
                ok, why = False, "copy"
            if ok and h in seen:
                ok, why = False, "dup"
            why_c[why] = why_c.get(why, 0) + 1
            if ok:
                seen.add(h)
                rows["text"].append(text); rows["ntok"].append(n); rows["style"].append(meta["style"])
                rows["name"].append(meta["name"]); rows["hash"].append(h)
                rows["model"].append(mname)
        fn = f"{a.out}/gpu{a.gpu}_s{a.seed}_{shard:05d}.parquet"
        pq.write_table(pa.table(rows), fn + ".tmp")
        os.replace(fn + ".tmp", fn)
        rec = {"gpu": a.gpu, "shard": shard, "time": time.time(), "elapsed": time.time() - t0,
               "gen_tok": gen_tok, "gen_s": dt, "kept": len(rows["text"]), "kept_tp_tok": sum(rows["ntok"]),
               "reasons": why_c}
        statsf.write(json.dumps(rec) + "\n"); statsf.flush()
        print(json.dumps(rec), flush=True)

    call = 0
    while time.time() - t0 < a.hours * 3600 and call < a.max_calls:
        prompts, metas = zip(*[make_prompt() for _ in range(a.prompts_per_call)])
        g0 = time.time()
        outs = llm.generate(list(prompts), sp, use_tqdm=False)
        dt = time.time() - g0
        items, gen_tok = [], 0
        for o, m in zip(outs, metas):
            for c in o.outputs:
                gen_tok += len(c.token_ids)
                if c.finish_reason == "stop":
                    items.append((c.text, m))
                else:
                    items.append(("", m))  # truncated: counted as 'len'
        if pending is not None:
            drain(*pending)
            shard += 1
        pending = (cpu.map_async(filt, items, chunksize=64), shard, gen_tok, dt)
        call += 1
    if pending is not None:
        drain(*pending)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
