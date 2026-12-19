"""Record-and-replay of launch-bound stages with CUDA graphs.

A stage that is a fixed chain of small GPU operations (the same kernels on
the same shapes every call) costs the host one framework call and one
launch per operation: ~17 us + ~5 us each, thousands per micro-batch. A
CUDA graph records the chain once and replays it with ONE call; the GPU
runs the same kernels on the same buffers, so the results are those of the
eager stage, and the host's part shrinks to the copies in and out.

Three entry points, one mechanism:
    replay.call(fn, tensors, consts)     a NO-GRADIENT stage
    replay.apply(Fn, tensors, consts)    a custom autograd Function: its
                                         forward and its backward are two
                                         no-gradient stages
    replay.compiled(fn)                  a differentiable chain of plain
                                         torch ops: torch.compile hands
                                         its forward and backward graphs
                                         to call()

    out = replay.call(fn, tensors, consts)      # == fn(*tensors, *consts)

fn: a NO-GRADIENT function of CUDA tensors (and constants) returning a
tensor or a tuple of tensors. What must hold for the recording to be valid
(nothing here can check it; SEAM_REPLAY_CHECK below compares with eager):
  * the operations issued depend only on the SHAPES and on `consts`, never
    on tensor values (no .item(), no nonzero / unique / masked_select, no
    Python branch on data), and nothing waits for the GPU;
  * every scalar a kernel takes is the same on every call: a host scalar
    is baked into the recording (pass anything that varies as a tensor, or
    put it in `consts`, which is part of the key);
  * the stage writes nothing but its outputs (a write into a caller's
    tensor would go to the recording-time buffer).
The inputs are copied into static placeholders and the outputs are cloned
out, so ONE recording serves every layer and its outputs stay valid for as
long as the caller holds them (the scan saves the slot ids for its
backward).

A recording is keyed by (fn, consts, shapes, dtypes, device). A stage whose
capture raises (an operation CUDA cannot record, e.g. a synchronous thrust
call) is marked failed and runs eagerly from then on; `failures()` lists
them. SEAM_NO_REPLAY=1 turns everything off (the eager reference).
SEAM_REPLAY_CHECK=N makes the first N replays of every recording also run
the eager stage and assert bit-identical outputs.

Memory: a recording keeps its intermediates' peak in a private pool for
the life of the process (per recording, not per layer).

What it does and does not buy (B200, 24 layers, 8 sequences per
GPU, bitmap kernels): the bookkeeping, the channel
scan (forward + backward) and its decay terms under replay take a
micro-batch from 20,503 to 11,479 launches and the profiled host time from
530 to 396 ms; the kernels' summed time goes UP from 309 to 318 ms (the
copies in and out: the scan's score block and its gradient are 0.6 GB
each), and the wall time lands ~35 ms above it (the stages still issued
by the host). Replayed kernels run back to back (measured from the trace:
the bookkeeping's ~105 kernels sum to 0.44 ms per call and span 0.48 ms;
issued eagerly under the profiler they span 3.6 ms, median gap 8 us), so
a replayed stage costs the GPU its kernels' own time and the host almost
nothing. What replay cannot do is shorten the kernels (~4 us for the
smallest): fewer, larger kernels remain the only way under the GPU's
time.

NEGATIVE: torch's own CUDA-graph mode (torch.compile mode
"reduce-overhead", SEAM_HEADS_CUDAGRAPHS in heads._c) raises "accessing
tensor output of CUDAGraphs that has been overwritten" in the head stages
unless every micro-batch starts with
torch.compiler.cudagraph_mark_step_begin(); with it the already-compiled
stages lose 66 launches per layer (8% of a layer's), one recording per
call site.
"""
from __future__ import annotations

import os
import warnings

import torch

_OFF = [bool(os.environ.get("SEAM_NO_REPLAY"))]
_CHECK = int(os.environ.get("SEAM_REPLAY_CHECK", "0") or 0)
_FAILED = object()
_cache: dict = {}
_fail: dict = {}
stats = {"captures": 0, "replays": 0, "eager": 0}


def enabled() -> bool:
    return not _OFF[0]


def set_enabled(on: bool) -> None:
    _OFF[0] = not on


def failures() -> dict:
    """{stage name: the capture's error} for stages that fell back."""
    return dict(_fail)


def reset() -> None:
    """Drop every recording (tests; a config change that `consts` and the
    shapes do not see)."""
    _cache.clear()
    _fail.clear()
    _stages.clear()
    _noapply.clear()
    for k in stats:
        stats[k] = 0


def _tup(out):
    return (out,) if isinstance(out, torch.Tensor) else tuple(out)


class _Rec:
    __slots__ = ("ins", "graph", "outs", "single", "checks", "alias")

    def __init__(self, ins, graph, outs, single):
        self.ins, self.graph, self.outs, self.single = ins, graph, outs, single
        self.checks = _CHECK
        # an output that IS an input (a Function saving its inputs for
        # backward) or an earlier output is handed back as that tensor,
        # not cloned: ("in", i) / ("out", k) / None
        al = []
        for j, o in enumerate(outs):
            hit = next((("in", i) for i, t in enumerate(ins) if o is t), None)
            if hit is None:
                hit = next((("out", k) for k in range(j) if o is outs[k]),
                           None)
            al.append(hit)
        self.alias = tuple(al)


def _capture(fn, tensors, consts):
    ins = tuple(t.detach().clone() for t in tensors)
    try:
        with torch.no_grad():
            # lazy initialisation (library handles, compiled stages,
            # extension loads) must happen before the recording
            fn(*ins, *consts)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = fn(*ins, *consts)
        stats["captures"] += 1
        return _Rec(ins, g, _tup(out), isinstance(out, torch.Tensor))
    except Exception as e:                       # noqa: BLE001
        name = getattr(fn, "__name__", str(fn))
        _fail[name] = repr(e)[:400]
        warnings.warn(f"replay: {name} cannot be recorded, running it "
                      f"eagerly ({repr(e)[:200]})")
        return _FAILED


def call(fn, tensors, consts=(), borrow=()):
    """fn(*tensors, *consts), replayed from a recording when possible.

    borrow: indices of outputs handed back as the recording's own buffers
    instead of clones: valid only until this stage is replayed again, for
    outputs the caller consumes at once (the scan's boundary writes its
    replacement rows, 2 x 67 MB per layer, straight into the state)."""
    if (_OFF[0] or not tensors or not all(t.is_cuda for t in tensors)
            or torch.cuda.is_current_stream_capturing()):
        stats["eager"] += 1
        return fn(*tensors, *consts)
    sig = (fn, consts, tuple((tuple(t.shape), t.dtype, t.device.index)
                             for t in tensors))
    rec = _cache.get(sig)
    if rec is None:
        rec = _cache[sig] = _capture(fn, tensors, consts)
    if rec is _FAILED:
        stats["eager"] += 1
        return fn(*tensors, *consts)
    for s, t in zip(rec.ins, tensors):
        s.copy_(t)
    rec.graph.replay()
    stats["replays"] += 1
    out = []
    for j, (o, al) in enumerate(zip(rec.outs, rec.alias)):
        out.append(o if (al is None and j in borrow) else
                   o.clone() if al is None else
                   tensors[al[1]] if al[0] == "in" else out[al[1]])
    out = tuple(out)
    if rec.checks > 0:
        rec.checks -= 1
        with torch.no_grad():
            ref = _tup(fn(*tensors, *consts))
        for i, (x, y) in enumerate(zip(out, ref)):
            if x.shape != y.shape or x.dtype != y.dtype or \
                    not torch.equal(x, y):
                raise AssertionError(
                    f"replay: output {i} of "
                    f"{getattr(fn, '__name__', fn)} differs from eager")
    return out[0] if rec.single else out


# --------------------------------------------------------------------------
# custom autograd Functions: forward and backward as two recordings
# --------------------------------------------------------------------------

class _Unsupported(Exception):
    pass


class _Ctx:
    """Stands in for an autograd Function's ctx inside a stage: collects
    what forward saves and sets, and serves it to backward."""

    def __init__(self, needs_input_grad):
        self.needs_input_grad = needs_input_grad
        self._saved = ()
        self._nondiff = ()

    def save_for_backward(self, *tensors):
        self._saved = tensors

    @property
    def saved_tensors(self):
        return self._saved

    def mark_non_differentiable(self, *tensors):
        self._nondiff = tensors

    def set_materialize_grads(self, value):
        if not value:
            raise _Unsupported("set_materialize_grads(False)")


class _Info:
    __slots__ = ("n_out", "single", "attrs", "nondiff", "gpat")

    def __init__(self, n_out, single, attrs, nondiff):
        self.n_out, self.single = n_out, single
        self.attrs, self.nondiff = attrs, nondiff
        self.gpat = {}


def _has_tensor(v):
    if isinstance(v, torch.Tensor):
        return True
    if isinstance(v, (tuple, list)):
        return any(_has_tensor(x) for x in v)
    if isinstance(v, dict):
        return any(_has_tensor(x) for x in v.values())
    return False


class _Stage:
    """The two stages of one Function class: fwd(*tensors, nig, *consts)
    -> (*outputs, *saved) and bwd(*grad_outputs, *saved, key, gmask) ->
    the tensor gradients. Both run the class's own forward / backward on
    a stand-in ctx, so recorded and eager execute the same code. What the
    forward leaves on ctx besides tensors (ctx.meta, ...) depends only on
    the key and is kept from the eager run that made the recording."""

    def __init__(self, cls):
        self.cls = cls
        self.info = {}

        def fwd(*a):
            return self._fwd(*a)

        def bwd(*a):
            return self._bwd(*a)
        fwd.__name__ = cls.__name__ + ".forward"
        bwd.__name__ = cls.__name__ + ".backward"
        self.fwd, self.bwd = fwd, bwd      # one object each: the key

    @staticmethod
    def key(nig, consts, tensors):
        return (nig, consts, tuple((tuple(t.shape), t.dtype)
                                   for t in tensors))

    def _fwd(self, *a):
        nt = next(i for i, x in enumerate(a)
                  if not isinstance(x, torch.Tensor))
        tensors, nig, consts = a[:nt], a[nt], a[nt + 1:]
        c = _Ctx(nig + (False,) * len(consts))
        out = self.cls.forward(c, *tensors, *consts)
        outs = _tup(out)
        saved = c._saved
        attrs = {k: v for k, v in c.__dict__.items()
                 if k not in ("needs_input_grad", "_saved", "_nondiff")}
        if any(not isinstance(t, torch.Tensor) for t in outs + tuple(saved)):
            raise _Unsupported("a non-tensor output or saved value")
        if _has_tensor(attrs):
            raise _Unsupported("a tensor kept on ctx outside "
                               "save_for_backward")
        nd = tuple(i for i, o in enumerate(outs)
                   if any(o is n for n in c._nondiff))
        self.info[self.key(nig, consts, tensors)] = _Info(
            len(outs), isinstance(out, torch.Tensor), attrs, nd)
        return (*outs, *saved)

    def _bwd(self, *a):
        nt = next(i for i, x in enumerate(a)
                  if not isinstance(x, torch.Tensor))
        ten, ikey, gmask = a[:nt], a[nt], a[nt + 1]
        info = self.info[ikey]
        it = iter(ten)
        gouts = tuple(next(it) if m else None for m in gmask)
        c = _Ctx(ikey[0] + (False,) * len(ikey[1]))
        c._saved = tuple(it)
        c.__dict__.update(info.attrs)
        g = _tup(self.cls.backward(c, *gouts))
        info.gpat[gmask] = tuple(x is not None for x in g)
        return tuple(x for x in g if x is not None)


class _Replayed(torch.autograd.Function):
    """st.cls with its forward and its backward each replayed from a
    recording. Inputs: (stage, number of tensor args, *tensors, *consts)."""

    @staticmethod
    def forward(ctx, st, nt, *a):
        tensors, consts = a[:nt], a[nt:]
        nig = tuple(bool(x) for x in ctx.needs_input_grad[2:2 + nt])
        res = _tup(call(st.fwd, tensors, (nig, *consts)))
        ikey = st.key(nig, consts, tensors)
        info = st.info[ikey]
        outs, saved = res[:info.n_out], res[info.n_out:]
        ctx.save_for_backward(*saved)
        ctx._replay = (st, ikey)
        if info.nondiff:
            ctx.mark_non_differentiable(*[outs[i] for i in info.nondiff])
        return outs[0] if info.single else outs

    @staticmethod
    def backward(ctx, *gouts):
        st, ikey = ctx._replay
        gmask = tuple(g is not None for g in gouts)
        gt = tuple(g for g in gouts if g is not None)
        res = _tup(call(st.bwd, gt + tuple(ctx.saved_tensors),
                        (ikey, gmask)))
        it = iter(res)
        return (None, None) + tuple(next(it) if p else None
                                    for p in st.info[ikey].gpat[gmask])


_stages: dict = {}
_noapply: dict = {}


def apply(cls, tensors, consts=()):
    """cls.apply(*tensors, *consts) for a custom autograd Function whose
    forward and backward are fixed chains of GPU operations: each is
    replayed from its own recording (shared by every layer). What forward
    saves for backward is cloned out per call (the layer's own copy, as in
    eager; tensors that are the Function's inputs are handed through), and
    copied back into the backward recording's placeholders.

    Beyond call()'s conditions: the Function must not write into its
    arguments or into module buffers (evidence accumulators), in forward
    or backward; ctx may carry non-tensor attributes only."""
    if (_OFF[0] or cls in _noapply
            or not all(t.is_cuda for t in tensors)
            or torch.cuda.is_current_stream_capturing()):
        return cls.apply(*tensors, *consts)
    st = _stages.get(cls)
    if st is None:
        st = _stages[cls] = _Stage(cls)
    try:
        return _Replayed.apply(st, len(tensors), *tensors, *consts)
    except _Unsupported as e:
        _noapply[cls] = repr(e)
        _fail[cls.__name__] = repr(e)
        return cls.apply(*tensors, *consts)


# --------------------------------------------------------------------------
# plain torch stages WITH gradients: torch.compile with a recording backend
# --------------------------------------------------------------------------

def _fx_compiler(kind):
    def compiler(gm, example_inputs):
        meta = {}

        def stage(*tensors):
            out = gm(*tensors)
            single = not isinstance(out, (tuple, list))
            outs = (out,) if single else tuple(out)
            # non-tensor outputs (None, constants) depend only on the
            # graph: kept from the eager run
            meta["pat"] = tuple(None if isinstance(o, torch.Tensor) else (o,)
                                for o in outs)
            meta["single"] = single
            return tuple(o for o in outs if isinstance(o, torch.Tensor))
        stage.__name__ = f"compiled.{kind}"

        def run(args):
            ts = tuple(args)
            args.clear()
            if not ts or not all(isinstance(t, torch.Tensor) for t in ts):
                return gm(*ts)
            res = iter(_tup(call(stage, ts)))
            outs = [next(res) if p is None else p[0] for p in meta["pat"]]
            return outs[0] if meta["single"] else outs
        run._boxed_call = True
        return run
    return compiler


def compiled(fn):
    """fn (plain torch ops on fixed shapes, differentiable) compiled so
    that its forward and its backward are each ONE replayed recording:
    torch.compile with a backend that takes the forward and backward
    graphs autograd's ahead-of-time tracer produces (the activations the
    backward needs are explicit outputs of the first and inputs of the
    second) and runs each through call(). The graphs execute the SAME
    aten kernels as eager (no fusion, no decomposition), so the forward
    values are eager's bit for bit; the backward's are eager's formulas
    in the tracer's order (rounding). Each call pays torch.compile's
    guard check plus the copies in and out."""
    from torch._dynamo.backends.common import aot_autograd
    backend = aot_autograd(fw_compiler=_fx_compiler("forward"),
                           bw_compiler=_fx_compiler("backward"))
    return torch.compile(fn, backend=backend, dynamic=False)
