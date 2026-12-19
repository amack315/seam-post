"""Shared pieces of the simple-Python synthetic corpus pipeline.

The tinypython_2k tokenizer (OpenAI circuit_sparsity) and the simplicity
filter that both the exemplar pool and the generated samples go through.

The filter aims at the paper's "especially simple and repetitive idioms"
component (arXiv 2511.13653, App. A.6): short, self-contained, stdlib-only
Python with shallow nesting, no data blobs, no degenerate loops.
"""
import ast
import hashlib
import os
import re
import warnings
import zlib

warnings.filterwarnings("ignore", category=SyntaxWarning)

TOK_URL = "https://openaipublic.blob.core.windows.net/circuit-sparsity/tinypython"
PAT = r"""[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

ALLOWED_IMPORTS = {
    "math", "random", "collections", "itertools", "functools", "string", "re",
    "sys", "os", "typing", "dataclasses", "enum", "time", "datetime", "json",
    "copy", "heapq", "bisect", "statistics", "operator", "abc", "fractions",
    "decimal", "unittest", "doctest", "textwrap", "array", "queue", "__future__",
}

_enc = None


def tok():
    global _enc
    if _enc is None:
        import tiktoken
        from tiktoken.load import data_gym_to_mergeable_bpe_ranks
        d = os.environ.get("TINYPYTHON_TOK_DIR", TOK_URL)
        ranks = data_gym_to_mergeable_bpe_ranks(f"{d}/vocab.bpe", f"{d}/encoder.json")
        _enc = tiktoken.Encoding("tinypython_2k", pat_str=PAT, mergeable_ranks=ranks,
                                 special_tokens={"<|endoftext|>": 2047})
    return _enc


def ntok(s):
    return len(tok().encode_ordinary(s))


def norm_hash(code):
    """Hash of the code with comments, blank lines and trailing spaces removed."""
    lines = []
    for ln in code.splitlines():
        ln = re.sub(r"#.*$", "", ln).rstrip()
        if ln:
            lines.append(ln)
    return hashlib.blake2b("\n".join(lines).encode(), digest_size=12).hexdigest()


def _depth(node, d=0):
    blocks = (ast.For, ast.While, ast.If, ast.With, ast.Try, ast.FunctionDef,
              ast.AsyncFunctionDef, ast.ClassDef, ast.AsyncFor, ast.AsyncWith)
    m = d
    for ch in ast.iter_child_nodes(node):
        m = max(m, _depth(ch, d + 1 if isinstance(ch, blocks) else d))
    return m


def check(code, min_tok=40, max_tok=1024, max_lines=100, max_depth=4):
    """Return (ok, reason, ntokens). ntokens is 0 when rejected before tokenizing."""
    if not code or len(code) > 6000:
        return False, "len", 0
    lines = code.splitlines()
    if len(lines) > max_lines:
        return False, "lines", 0
    if max(len(l) for l in lines) > 120:
        return False, "longline", 0
    nonascii = sum(1 for c in code if ord(c) > 127)
    if nonascii > 0.01 * len(code):
        return False, "nonascii", 0
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False, "parse", 0
    if not tree.body:
        return False, "empty", 0
    strchars = 0
    nstmt = 0
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            for m in mods:
                if m.split(".")[0] not in ALLOWED_IMPORTS:
                    return False, "import", 0
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            strchars += len(n.value)
        elif isinstance(n, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            k = len(n.elts) if hasattr(n, "elts") else len(n.keys)
            if k > 24:
                return False, "datablob", 0
        if isinstance(n, ast.stmt):
            nstmt += 1
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ds = ast.get_docstring(n, clean=False)
            if ds:
                strchars -= len(ds)  # docstrings are prose, not data
    if nstmt < 3:
        return False, "trivial", 0
    if strchars > 0.45 * len(code):
        return False, "strings", 0
    if _depth(tree) > max_depth:
        return False, "depth", 0
    # degenerate repetition: many identical non-trivial lines, or very compressible
    nontriv = [l.strip() for l in lines if len(l.strip()) > 8]
    if nontriv and len(set(nontriv)) < 0.6 * len(nontriv):
        return False, "repeat", 0
    if len(code) > 400 and len(zlib.compress(code.encode())) < 0.18 * len(code):
        return False, "compress", 0
    n = ntok(code)
    if n < min_tok or n > max_tok:
        return False, "ntok", n
    return True, "ok", n
