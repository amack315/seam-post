# How SEAM works

SEAM (Sparse Edge, Associative Memory-based transformer) is a language
model: it reads text one token at a time and predicts the next token, like
GPT-2. It differs from a standard transformer in three ways.

1. **The hidden state is a short list of named features, not a dense
   vector.** A standard transformer represents each position by a vector
   of, say, 1024 floating-point numbers whose meaning is spread across all
   of them. SEAM represents each position by at most 128 *(feature id,
   value)* pairs. A feature id is an index into a dictionary of 1,179,648
   possible features (294,912 in the code model), and each id is meant to mean one thing ("the current
   token is *cat*", "a token like *dog* or *cat*", "something the network
   itself invented"). Everything else is absent (exactly zero).
2. **Weights are wiring diagrams, not matrices.** Instead of a matrix that
   connects every unit to every other unit, each feature has a short list
   of outgoing connections ("edges"), from 8 to 128 depending on the
   table, each with a weight. Which features are connected is learned
   during training: weak connections are periodically swapped for better
   ones ("rewiring"). (One small dense part is kept on purpose: the MLP's
   *workspace*, a 128-wide linear map, section 5.)
3. **Attention is a memory indexed by feature id.** Earlier positions store
   "when these features were present, these other features were too";
   later positions look up the features they currently hold. Every
   retrieved feature is also labelled by which of 8 attention *heads*
   retrieved it, so the network can tell, for example, "the previous
   token" from "the token that followed the last occurrence of this one".

The point of all three: the work per token and the parameter count grow
with (number of features x connections per feature), not with the square of
a hidden width, and every quantity inside the model is a named feature that
can be inspected.

This document explains what the model computes, in the order it computes
it. Each section starts in plain words and then gives the precise rule.
Short notes marked **In the code** say where it is implemented; they can be
skipped. Names in `code font` are settings in `seam/config.py`
(`SeamConfig`) unless said otherwise. How to train is in `TRAINING.md`.

**The two released models.** Two SEAM models were trained with the same
configuration (*the recipe*, `TRAINING.md`) and differ only in their data
and in the sizes that follow from it. Numbers in this document are those
of the language model; where the code model differs, its number follows in
brackets, e.g. "131,072 [32,768] core features".

| | language model | code model |
|---|---|---|
| training text | FineWeb-Edu (English web pages) | simple-python-synth (short synthetic Python files) |
| tokenizer, vocabulary | GPT-2's, 50,257 tokens | a 2,048-token Python tokenizer (`tinypython_2k`) |
| sequence length | 1,024 tokens | 256 tokens |
| layers | 12 | 12 |
| core features (`m_core`) | 131,072 | 32,768 |
| category (meta) features (`embed_metas`) | 2,048 | 128 |
| free features | 78,767 | 30,592 |
| dictionary size (`m`, all ids) | 1,179,648 | 294,912 |
| attention chunk (`C_chunk`) | 512 tokens | 256 tokens (the whole sequence) |
| parameters | 2.43 billion | 522 million |

Everything else (the stream of 128 entries, 8 heads, 4,096 neurons per MLP
layer with 256 firing, a drive width of 128, the 128-wide workspace, the
8,192-wide readout, the rewiring rules) is the same in both.

---

## Glossary

Terms in the order you will meet them.

| term | meaning |
|---|---|
| **feature**, **id** | One entry of the model's dictionary of `m` = 1,179,648 [294,912] named features, identified by an integer id. |
| **stream** | The list of (feature id, value) pairs at one position, passed from layer to layer (a transformer's "residual stream"). At most `K` = 128 entries, sorted by id. |
| **support** | The set of ids present in a stream (the ones with nonzero value). |
| **normalized value** (`x_hat`) | A stream value after normalization: divided by the root-mean-square of the position's values, times a learned per-feature gain. Every module reads these. |
| **top-k** | Keep the k largest entries, drop the rest. Wherever a selection decides what is written into the stream, "largest" means the largest value, and an entry that is not positive is dropped: stream values are never negative. Selections over intermediate quantities (the strongest features of a position, query terms, read scores, proposals before a merge) take the largest absolute value. |
| **merge** | How a module writes into the stream: its proposals are added to the current entries (same id: values add) and the `K` largest results survive; a result that is not positive is dropped. Features can therefore enter and leave the stream at any layer, and a negative proposal can lower or remove a feature that is present. |
| **slot** | One of the `K` positions in a stream's list. |
| **embedding event** | A feature that the input switches on directly: "the current token is v", or one of v's categories (below). |
| **meta feature**, **membership** | A meta feature ("meta") is one of 2,048 [128] category features that tokens share; a membership is the fact that a token switches one on. Which memberships a token has is learned during training (section 10). A membership is **on trial** (tried at a positive value while its gradient is measured) or **established** (it passed the swap test). |
| **core feature** | A feature that describes the current position itself: its token, its categories, or something the MLP computed. Ids 0 to 131,071 [32,767] (`m_core`). |
| **free feature** | A core feature that no token and no category switches on: an id the network gives a meaning to itself. The token and category features take the lowest ids, 52,305 [2,176] of them, so ids 52,305 to 131,071 (78,767 ids) [2,176 to 32,767, 30,592 ids] are free. The MLP creates new features only in free ids (section 5). |
| **head** | One of 8 attention heads. A head is a label, not a separate network: it says which of 8 routes brought a feature in. Heads are shared by all layers. |
| **attention feature**, (i, h) | "Core feature i, brought in from an earlier position by head h". A separate id for each head and each core feature (`m_head` = `m_core`). |
| **channel** | 0 for core features, h + 1 for head h. There are 9 channels. |
| **positional head** | A head that copies features from a fixed offset back: "the features of the token 1 (or 2, 3, ...) positions ago". Learned weights say how much each offset contributes to each head. |
| **pool** | The 32 strongest features of a position (24 core + 8 attention), used as its keys and as the source of its queries and values. |
| **key**, **query**, **value** | As in any attention: a position stores values under keys; a later position's query looks up matching keys and reads their values. Here all three are sets of feature ids with coefficients. |
| **memory**, **state** | Per layer and sequence, a sparse table: for each key feature, the value features stored under it with their weights. Older entries fade by a learned decay factor. |
| **ledger** | The list of distinct key (or value) features written so far in a sequence, in order of first appearance. A feature's position in it is its *slot*; the memory is indexed by slots. |
| **chunk**, **eviction** | The memory is processed in chunks of 512 [256] tokens. Within a chunk it is exact; at the end of each chunk every key keeps only its 128 largest value entries (the rest are evicted). In the code model a chunk is the whole sequence, so an eviction never affects a read. |
| **score**, **read** | What a query retrieves: for each value feature, the sum over matching keys of query weight x stored weight. |
| **decode** | Choosing which retrieved values become stream entries, and under which head label. |
| **induction** | The pattern "... A B ... A -> predict B": find the earlier occurrence of the current token and copy what followed it. Standard transformers learn it with two attention heads; it is a key capability for in-context learning. |
| **copy readout** | A direct path from a retrieved token feature to that token's output logit. |
| **parity code** | A fixed random +-1 vector for each feature id (never learned), used where a feature must be turned into a dense vector without a learned table: attention's decay and the final readout. |
| **densify** | Turn a sparse stream into a dense vector by summing each feature's parity code times its value. |
| **edge table**, **adjacency** | A feature's (or a neuron's) list of outgoing connections: target ids (`adj`, integers) and weights (a table of the same shape). "Fan-out" = list length; a target's **in-degree** is how many rows point at it. |
| **gate** | The MLP's routing table: which features a feature can write to (8 targets each: itself, or for an attention feature its core feature, plus 7 free features). |
| **neuron** | One of 4,096 hidden units per MLP layer. Neurons have no weights of their own; features connect to them through the drive table, and they write through the push table. |
| **kept neuron** | One of the 256 neurons with the largest input at a position; only kept neurons fire. |
| **drive table** (`a1s`, `g1s`) | The MLP's edge table from features to neurons: which 128 neurons each feature drives (the *drive width*), and with what weights. |
| **push table** (`push_b`, `push_w`) | The MLP's edge table from neurons to output features: which 32 free features each neuron writes to ("pushes onto"), and with what weights. |
| **workspace** | A small dense, linear path inside the MLP: the whole stream is summarized as a 128-number vector, which adds a learned amount to the value of every output the gate selects (section 5). |
| **rewiring** | Replacing weak edges by better ones between training steps. |
| **tracked shadow** | A candidate edge that is not wired yet but whose usefulness is measured as if it were. Each row tracks its live edges and a few shadows. |
| **evidence** | Running sums of an edge's (or shadow's) gradient and squared gradient, used to judge whether it would help. |
| **swap test** | The rule that decides whether a shadow should replace a live edge: predicted gain of adding the shadow vs predicted loss from removing the weakest live edge. |
| **nomination**, **race**, **reservoir** | How new shadow candidates are found: during the backward pass, each row keeps a small random sample of untracked targets that co-occurred with it, weighted by gradient (the "race" is the sampling method, the "reservoir" the sample). |
| **admission**, **grace** | Moving nominated candidates into the tracked set (admission), and protecting a new shadow from being replaced for 32 steps so it can collect evidence (grace). |
| **wiring freeze** | An optional saving: once no edge can be swapped any more (75% of the run), the rewiring bookkeeping (shadows, evidence, nominations) is dropped. It does not change what the model computes; the released models were trained without it (section 8). |
| **price** | A number attached to each target of an edge table that grows with the target's in-degree beyond a wanted profile; a swap onto an expensive target needs a correspondingly larger predicted gain (section 8). |
| **EdgeAdam** | The optimizer for the weights of every edge table (`TRAINING.md`). |
| **visit tiers** | Updating frequently used rows of a table more often than once per training step (`TRAINING.md`). |
| **recipe** | The training configuration of the released SEAM models (`TRAINING.md`). |
| **oracle** | A slow, simple, double-precision implementation that defines what the fast kernels must compute; tests compare against it. |
| **nats** | Unit of the loss (natural-log cross-entropy). |

---

## 1. The stream

**In plain words.** Each position carries a list of at most 128 features
with values, kept sorted by id. A module (attention or MLP) never edits the
list in place: it proposes features with values, the proposals are added
to what is there, and the 128 largest survive. This lets a feature appear
at any layer and lets weak features disappear.

**Precisely.** A position holds `idx` (128 int32 ids, ascending) and `val`
(their values). Modules read normalized values

    x_hat_i = gain_i * val_i / RMS(val)

(RMS over the position's 128 values, zeros included; `gain` is a learned
per-feature scale). A module writes up to `K_out` proposals; proposals for
an id already present add to it; the `K` = 128 entries of largest value
survive. Exact ties go to the smaller id.

**Values are never negative.** A feature is either present, with a
positive value that says how strongly, or absent. A proposal may be
negative (it lowers the value its feature holds), but if the result is not
positive the feature is dropped: it is written as an exact 0 and passes no
gradient. So a feature id never means one thing at positive values and
another at negative ones; opposite concepts need two features. The
embedding's values are positive by construction. (Weights, gains and
normalized values `x_hat` can still have either sign.)

**Zero means absent.** A value of exactly 0 is treated as no feature: it
never beats a nonzero entry in any selection, and it passes no gradient to
any parameter (every gradient through it is multiplied by its zero value).
Anything that counts features (statistics, rewiring) skips zeros. Zeros
exist only where there is nothing to fill a slot with, mainly at the start
of a sequence.

**Two halves.** The 128 slots are split: 64 *core* slots
(core features, ids below 131,072 [32,768]) followed by 64 *attention* slots
(attention features, ids above). Each half has its own top-64 merge, so a
module that writes core features cannot push out attention features or
vice versa. Because every core id is smaller than every attention id, the
list stays sorted.
## 2. The input: embedding

**In plain words.** The current token switches on its own feature plus
the features of the categories it belongs to: up to 18 of 2,048 [128]
*meta features* that many tokens share. Which categories a token belongs
to is not given to the model; it is learned during training (section 10).
These at most 19 features are the core part of layer 0's stream. Nothing
about earlier tokens is in the embedding; the attention brings that in.

**Precisely.**

* *Token events.* Each vocabulary token v has its own feature
  (`embed_win` = 1: the current token only).
* *Meta features* (`embed_metas` = 2048 [128], `embed_meta_k` = 18). That
  many core ids are meta features. Each token has a row of 18 slots; a
  filled slot names one meta the token switches on (a *membership*). At
  the start of training almost every slot is empty: meta number a has one
  member, the a-th most frequent token of the training data. The rule of
  section 10 fills, tests and empties slots between training steps.
* *Values.* Every entry of a token's row has a learned value
  (`embed_values`, one row per token): the token's own feature starts
  at 1, a new membership at 0.4. Membership values are kept at or above
  zero: a value the optimizer drives to zero is clamped there, and zero
  means absent.
* *Id order* (`embed_order` = "random"): the 50,257 [2,048] token and
  2,048 [128] meta features occupy the lowest ids (0 to 52,304 [0 to
  2,175]) in one random order. Ids above them, up to 131,071 [32,767],
  are *free features*: only the network itself can switch them on, and
  they are the only ids in which the MLP creates new features (section 5).
* *Layer 0's stream.* The up to 19 embedding entries, padded with
  zero-valued entries to 64 core slots, and 64 zero-valued attention
  slots. Layer 0's attention fills the attention slots; the MLP fills
  the core slots.

The membership table, its values and the evidence the rule has collected
are stored inside model checkpoints.

**In the code:** `seam/embedding.py` (tables), `seam/meta_rewire.py`
(the membership rule).

## 3. A layer

Each layer runs attention, then the MLP. Both released models have 12
layers (`--layers 12`).

    stream -> attention (writes attention slots) -> MLP (writes core slots) -> stream

Each half reads the normalized stream and writes through its own merge,
scaled by a learned factor `gamma` (initially 1/sqrt(2 x number of
layers)).

**In the code:** `seam/reference/block.py`.

## 4. Attention

### 4.1 What it does, in plain words

Attention at position t brings in features from earlier positions, each
labelled by the head that brought it. It has two parts.

* **Positional heads** copy features from fixed offsets back: head 0
  might copy "the token 1 position ago", head 3 a blend of the last 10
  tokens. These replace the "context window" a standard model would put in
  the embedding.
* **Content lookup** works like a database. Every position stores its
  value features (4 per position) under its key features (its 32 strongest
  features). A later position builds queries from its own features ("find
  positions where feature j was present in channel g") and reads what was
  stored under matching keys.

The head labels make induction (the pattern "... A B ... A -> predict B")
a short chain. At the position of B, the positional head that looks one
token back writes "(A, previous-token head)": that feature becomes one of
B's keys, next to B's value. At the second A, the query "find
(A, previous-token head)" matches exactly the positions whose previous
token was A, and reads B, labelled by the retrieving head. The copy
readout (4.5) turns that into a vote for B. The whole circuit is four
learned numbers shared by all tokens. Models trained this way learn
it.

### 4.2 Ids: core features and attention features

* Core feature i: id i, for i below `m_core` = 131,072 [32,768]
  (embedding events first, then free features).
* Attention feature (i, h), "core feature i brought in by head h": id
  `m_core + h * m_head + i`, for core features i below `m_head` and heads
  h = 0..7. `m_head` = `m_core`, so every core feature has a copy per
  head and the dictionary has `m` = 131,072 + 8 x 131,072 = 1,179,648 ids
  [32,768 + 8 x 32,768 = 294,912].
* Channel of a feature: 0 for core, h + 1 for head h.

### 4.3 One attention layer, step by step

All selections (which features are chosen) are not differentiated; the
values of the chosen features are, so every parameter that produces a value
gets a gradient.

**Step 1: positional heads.** Take the 32 strongest core features of each
of the 32 previous positions (`pos_k`, `pos_window`). For each core feature
i and head h, add up its normalized values at those positions, weighted by
`W_pos[h, s]` for offset s:

    u(i, h) = sum over s = 1..32 of  W_pos[h, s] * x_hat_{t-s}(i)

(a feature present at several offsets is summed). The 64 largest |u|
(`pos_out`) become proposals for the attention features (i, h), rescaled
so their RMS is 1 and multiplied by a learned scale `gamma_pos`, and merge
into the attention slots: each proposal adds to the value its feature
already holds, the 64 largest results are kept, and a result that is not
positive is dropped. Position t only reads positions before it.

**Step 2: keys (the pool).** From the stream after step 1, take the 24
strongest core features and the 8 strongest attention features (`pool`,
`key_attn`). These 32 are the position's keys. Their coefficients are the
normalized values rescaled so the core part and the attention part each
have length 1/sqrt(2) (`pool_split`): otherwise the many large positional
features would drown out the current token's own features. Because step 1
ran first, the keys include this layer's positional features, which is
what makes the induction chain above possible.

**Step 3: values.** Among the pool's core features, pick the 4 (`nu`) the
position stores as its values. Every core feature j has one learned
value weight per layer, `1 + 5 * v_j` (`v_diag`, starting at 0, so the
weight starts at 1):

    s_j    = (1 + 5 * v_j) * c_j                            (c_j = j's coefficient in the pool)
    values = the 4 pool core features with the largest s_j, with coefficients s_j normalized to length 1

(a negative score, possible only where a weight has gone negative, counts
as 0, so stored coefficients are never negative).

So a layer starts by storing each position's 4 strongest core features
and learns which features are worth storing more or less than their
strength suggests. The coefficients are the scores themselves; this is
how the weights learn (the choice of the 4 has no gradient, but their
coefficients do). The factor 5 only makes the weights learn 5 times
faster than the other dense parameters (`value_diag_scale`).

One edge case has a guard. Normalizing to length 1 divides by the
length of the 4 chosen scores, with a floor of 1e-15. If every one of a
position's scores is exactly zero (or their length is below the floor),
the coefficients are still computed the same way (zero for zero scores),
but no gradient flows back through them to the scores: dividing by the
floor would multiply it by 1e15. With the recipe's 24 core pool features
per position this case needs all 24 scores to be zero; a toy
model with a single usable pool feature per position reaches it now and
then (the model of the cross-GPU check script, `bench/rank_check.py`).

**Step 4: decay.** A forgetting factor per position, read from a small
dense summary of the pool:

    h     = sum over pool features j of  c_j * phi_j        (128 wide; phi_j = parity code of j, section 7)
    rho_t = exp(-softplus(<w_rho, h> + b_rho)),   at least 0.97 (`kv_rho_min`)

`w_rho` (128 numbers) and `b_rho` are learned per layer. The decay is
computed from the current position only (not from the memory), so the
whole sequence can be processed in parallel. At each step the memory
is multiplied by rho_t before new entries are added. Layers start with
different decay rates, from fast in layer 0 to slow in the last layer. The
0.97 floor keeps the computation in range in fp32.

**Step 5: queries.** Queries are built from the pool through a learned
edge table `W_Q`: each core feature i has 16 targets `wq_adj[i, s]` (the
first is i itself) with weights `W_Q[i, s]`, shared by all channels. A
pool entry with core part i, channel g and coefficient c proposes, for
every target j of i and every channel g', the query "key feature j in
channel g'" with weight

    W_Q[i, s] * A[g', g] * c

`A` is a learned 9 x 9 matrix: how strongly a feature seen in channel g
looks for keys in channel g'. Proposals for the same (j, g') add up. The
64 strongest queries are kept (`qk_k`), at least 2 per channel (`q_floor`)
so no channel is starved.

**Step 6: memory and read.** The memory of a layer, for one sequence, is a
table S[key, value]. After position t, every (key f, value v) pair of t is
added:

    S_t[f, v] = rho_t * S_{t-1}[f, v] + k_t[f] * v_t[v]

The read at position t uses the memory before t's own write (a position
never reads itself):

    z_t(v, g') = sum over queries (j, g') of  q_t(j, g') * S_{t-1}[(j, g'), v]

The read is kept separate per query channel g', so z has one score per
(value, channel). Keys and values are indexed through the ledgers
(glossary), so the table only has rows and columns for features that
actually occurred in the sequence. Within each 512-token [256-token] chunk the table
is exact; at each chunk boundary every key keeps its 128 largest entries
(`kv_cap`; ties broken by value id) and drops the rest. The eviction is
part of the model's definition: changing the chunk size changes what the
model computes.

**Step 7: output.** Choose what the read brings in, in two stages:

1. the 64 value features with the largest total score over channels,
   sum over g' of |z(v, g')| (`out_kv`);
2. for each channel, its 16 largest of those 64 (`out_kc`).

Then mix channels into heads with a learned 8 x 9 matrix `W_out`:

    o(v, h) = sum over g' of  W_out[h, g'] * z(v, g')

The 64 largest |o| become proposals for the attention features (v, h),
rescaled to RMS 1, times a learned `gamma_attn`, and merge into the
attention slots the same way as the positional proposals (step 1): the
64 largest resulting values are kept and nothing negative is written. A
negative query weight therefore works as "do not retrieve": it lowers a
score, and a feature whose result is not positive does not enter. The
rescaling matters: a read is a product of three normalized coefficients
and is about 100 times smaller than a positional proposal; without it
retrieved features would never win a slot and would never be trained.

### 4.4 The MLP sees both halves, writes only core

The MLP (section 5) reads all 128 entries; attention features have their
own MLP connections. It writes only core features, so the attention slots
pass through the MLP unchanged.

### 4.5 Copy readout

For each attention feature in the final stream whose core part is token
v's own feature, add `beta_h * |x_hat|` to v's output logit (one learned
`beta` per head, starting at 0). The vote uses the magnitude of the
normalized value: the stream value itself is positive, and the learned
normalization gain, whose sign means nothing here, is taken out.

### 4.6 Starting values, and why

* `A` starts as 1 on the diagonal and 0.5 elsewhere (`head_alpha`), then
  the 8 columns for attention input channels (queries made from
  attention features) are multiplied by 0.02 (`head_attn_in`). Reason: the positional channels are time-shifted
  copies of each other. A pool entry "(token two back, head 2)" would
  query "(token two back, head 1)", which the previous position always
  holds, so every position would read its previous position back. Those
  reads are large and crowd the induction read out of the attention
  slots.
* `W_out` sends channel h + 1 to a different head (a fixed permutation
  with no head mapped to itself) and the core channel to one random head,
  0.25 elsewhere (`head_beta`).
* `W_pos`: heads 0-2 copy offsets 1, 2 and 3 at weight 1 (so layer 0
  starts with the information of a 4-token window); the other heads are
  decaying blends of different lengths; every weight starts at least
  0.05.

Entries start well away from zero because an entry whose candidates never
win a slot gets no gradient and would stay where it started.

### 4.7 Learning W_Q's wiring

`W_Q`'s targets start as uniform random core features (apart from the
fixed first target, i itself, at weight 1; the others start at small
random weights, `qk_adj_init` = "random") and are rewired between steps
like every other edge table, with prices that keep its in-degrees close
to a Zipf profile (section 8). Each core feature's row tracks 64 targets:
its 16 live ones and 48 shadows. Their evidence comes from the gradient of the query
coefficients: for pool entry (i, g) and chosen query target j, the
gradient of the edge i -> j is `c * sum over g' of A[g', g] * dLoss/dq(j, g')`,
with the pool's coefficients normalized as a whole row (`wq_ev_norm` =
"row"). `A`, `W_out`, `W_pos`, `gamma_pos` and `beta` are ordinary dense
parameters (trained by AdamW).

### 4.8 In the code

`seam/heads.py` holds the readable reference of every step; the fast paths:

* step 1: `kernels/pos_heads.py` (one CUDA kernel per position: sort the
  window's ids, sum per head, select), reference `heads.positional`;
* step 5: `kernels/q_heads.py` (one kernel per position), reference
  `heads.head_queries`;
* step 6: `kernels/kv_chan_cuda.py` with `kernels/cuda/kv_chan.cu` and
  `kernels/cuda/kv_prep.cu`, reference `heads._chan_scan_ref`. Within a
  chunk, each earlier token wrote only 4 values, so a token's read adds
  up, per value slot, the chunk's writes to that slot weighted by how
  well the token's queries match each writer; carried memory from
  earlier chunks is added in the same pass. With two chunks per sequence
  the carried memory is kept as a compact list of entries per key
  instead of a fixed-size table. Going backward, one kernel per token
  turns the gradient of the 64 scores it read out into the gradients of
  its queries, of the keys it matched and of the values written before
  it. The decay factors of the memory come from `kernels/kv_decay.py`,
  the decay rate itself from `kernels/rho_fused.py`;
* steps 3 and 4 are `heads.values_and_decay`;
* the selection of the 64 value slots a token reads out, and their
  scores, is one kernel (`kernels/cuda/scan_select.cu`) that looks only
  at the value slots in use; the other wide selections (picking 64 out
  of 4,096-8,192 candidates) use `kernels/row_topk.py`. Exact ties go to
  the earliest candidate in both;
* step 7 (turning the 64 scores into output features):
  `kernels/decode_mix.py`, reference `heads.decode_mix`;
* the small steps between these (normalizing a stream, merging new
  features into it, masks): `kernels/stream_ops.py`.

Every fast path keeps the path it replaced behind an environment switch
(named in the docstring next to it) as its reference; the tests compare
the two.
## 5. The MLP

**In plain words.** The MLP decides two things for each position: WHERE to
write (which features to output, chosen by the gate) and WHAT to write
there (their values). A value has three ingredients: a small linear term
from the gate's own vote, the contributions of 4,096 hidden neurons, and
the *workspace*, a small dense summary of the whole stream. The gate,
the neurons' inputs and the neurons' outputs are edge tables; the
workspace is the model's one dense hidden computation.

The MLP writes only core features, and it creates new features only in
free ids. A token or category feature can be an output only because it
(or one of its head-labelled copies) votes for itself: the MLP carries
such features forward or drops them, and everything it computes lives in
free features, which therefore never share an id with a token's meaning.

**WHERE: the gate.** Each feature i has 8 target features `adj[i, s]`,
all core features, with weights `gadj[i, s]`. The first target is fixed:
for a core feature it is the feature itself (weight starting at 1), for
an attention feature (i, h) it is its core feature i (a small starting
weight). The other 7 targets are free features, both at the start and
whenever the rewiring replaces one (`gate_free_only`); they start as
uniform random free features (`gate_adj_init` = "random") at small random
weights. Every active feature votes for its targets:

    p_j = sum over active i and s with adj[i, s] = j of  gadj[i, s] * x_hat_i

The outputs are the 64 targets with the largest p_j; a target whose p_j
is not positive is not an output. A negative vote therefore counts
against a feature: enough of them outweigh its vote for itself and it
loses its slot. Because each core feature votes for itself, the gate
starts out as "keep what is there".

**WHAT, part 1: the neurons.** 4,096 neurons per layer (`sm_nh`). Each
active feature i (core or attention) drives 128 neurons `a1s[i, s]` with
weights `g1s[i, s]` (the *drive table*; 128 is the drive width,
`sm_delta`):

    u_n = sum over active i, s with a1s[i, s] = n of  g1s[i, s] * x_hat_i
    h_n = gelu(u_n)        (only the 256 neurons with the largest u fire: the kept neurons, `sm_ncap`)

Each neuron n writes ("pushes") onto 32 target features `push_b[n, s]`
with weights `push_w[n, s]` (the *push table*). What lands on an output
j is

    z_j = sum over kept n and s with push_b[n, s] = j of  push_w[n, s] * h_n

Pushes onto a feature the gate did not select are dropped: the neurons
change the values of the selected outputs, never which outputs are
selected. Two rules hold for every push edge: its target is a free
feature (`push_free_only`), and no feature receives more than 32 push
edges in one layer (`push_indeg_cap`; the rewiring enforces it, section
8). At the start each neuron's 32 targets are drawn from the features
that drive it, with any token or category feature among them redrawn as
a uniform random free feature, at random weights of size about
1/sqrt(32); the drive table's targets start as uniform random neurons
(`sm_a1_init` = "uniform").

**WHAT, part 2: the workspace** (`ws_rank` = 128). The same input stream
is also summarized as one dense vector:

    c   = sum over the stream's entries k of  x_hat_k * s_h(k) * E[core(k)]      (128 wide)
    q   = A_l c
    z_j = z_j + <R_j, q>                       for every selected output j

`E` holds one learned 128-number vector per core feature; an attention
feature (i, h) uses its core feature's vector E[i], scaled by a learned
factor `s_h` per head (core features use 1). `R` holds one learned
vector per core feature as an output. Both are shared by all layers;
`A_l` is a learned 128 x 128 matrix per layer, starting as the identity.
`R` starts at zero, so the workspace adds nothing at the start and grows
as it learns. Like the neurons, it changes the values of the selected
outputs, not which ones are selected.

**The value.** For each selected output j:

    y_j = max(0, res_j + p_j * (gamma_p + gamma_mlp * z_j))

`res_j` is j's current value if it was already in the stream (else 0).
If the result is not positive the feature is absent from the output (its
slot holds an exact 0), which is how the MLP removes a feature. A neuron
with a large negative drive would output about 0 after the gelu, so the
cap keeps the largest drives, not the largest magnitudes. The output is
the gate vote times (a small linear term + what the neurons and the
workspace deliver), so the gate's gradient reflects what is computed at
that target, which is what its rewiring learns from. The term `gamma_p *
p_j` keeps an output trainable even when no push lands on it.

Per position this costs about 128 x 128 drive additions, 128 x 8 gate
votes, the pushes of the 256 kept neurons that land on the 64 outputs,
and the workspace's 128-wide sum. Parameters per layer: `m x (8 + 128)`
gate and drive weights, 4,096 x 32 push weights and the 128 x 128 matrix
`A_l`; the workspace's `E` and `R` (131,072 [32,768] x 128 each) are
shared by all layers.

**In the code:** `seam/kernels/gated_sparse_mlp.py` (the MLP site; the
push table's kernels in `seam/kernels/push_ops.py`) and its reference
`seam/reference/gated_sparse_mlp.py`; `seam/push_mlp.py` (the push
table: starting wiring, evidence, rewiring); `seam/workspace.py` with
`seam/kernels/workspace_ops.py` (the workspace); the tables are built in
`seam/reference/block.py` (`_init_sparse`). Which selections rank by the
signed value and clamp their output is the switch `pos_sel`
(`seam/kernels/selmode.py`; the released models set every site,
`--pos-sel all`).

## 6. Keeping what the merges throw away

When a merge pushes a feature out of the stream, its value is lost. The
eviction dump (`evict_dump`) keeps it in a side channel: every evicted
value, scaled by a learned factor (initially 0.1), is added through the
feature's readout code into a dense vector per position (8,192 wide, the
readout's width, section 7), which is added to the final readout's
input. The stream itself stays an exact
top-128 list; the dump only lets the readout see what was lost, and gives
evicted features a path for gradient.

## 7. The readout and parity codes

**Parity codes.** Every feature id has a fixed random +-1 vector, built
from the bits of the id (a random binary matrix applied to the id's bits,
mapped to +-1, scaled by 1/sqrt(width)). They are never learned. The
checkpoint stores only the random binary matrix (`hash_M`, `hash_M_phi`);
at load the codes of every id are computed from it and held in GPU memory
as a packed table of sign bits (`sign_table`, `phi_table`). One set (128 wide) is
used by attention's decay; an independent set (8,192 wide, `unembed_d`)
by the readout.

**Readout.** The final stream is normalized, turned into an 8,192-wide
dense vector by summing each feature's readout code times its value
(plus the eviction dump), and multiplied by a learned output matrix
`W_U` (vocabulary x 8,192) to give the logits; the copy readout (4.5)
adds its votes. This, the 128-wide summary behind attention's decay
(4.3, step 4) and the MLP's 128-wide workspace (section 5) are the only
dense vectors in the model.

**In the code:** `seam/hash.py` (codes), `seam/kernels/densify.py`,
`seam/reference/unembed.py`.
## 8. Learning the wiring

**In plain words.** Every edge table (the gate, the drive table, the push
table, `W_Q`) has a fixed number of connections per row. Training
adjusts their weights by gradient descent like any parameter, but
*which* targets a row connects to is decided separately, between
training steps:

1. Each row also follows some candidate targets it is not connected to
   (*shadows*). For live edges and shadows alike, the backward pass
   records how much the loss would have changed per unit of weight
   (*evidence*), as if the shadow were connected with weight 0.
2. New candidates are found by *nomination*: during the backward pass
   each row keeps a small random sample of targets that were active
   together with it, favouring large gradients.
3. Every 32 steps each row is checked: if its best shadow is predicted to
   reduce the loss more than its weakest live edge contributes, they swap
   (the *swap test*). Shadows that turned out useless are replaced by
   nominees.
4. Swapping is allowed less and less as training goes on, and stops at
   75% of the planned run. From then on the wiring is fixed. (The code
   can also stop the measurements, nominations and checks at that point
   and free their memory, the *wiring freeze* below; the released models
   were trained without it.)
5. Some targets would collect far more edges than others ("the rich get
   richer": a target that is already used often is where new evidence
   shows up). *Prices* make a swap onto an over-used target harder, and
   the push table has a hard limit of 32 edges per target.

**The evidence.** For each tracked slot (live or shadow) the backward pass
accumulates `ev` (the sum of the slot's per-token gradient) and `ev2` (the
sum of its square). Both fade by 5% at each check (`gate_ev_decay`), so
they cover roughly the last 20 checks. `|ev| / sqrt(ev2)` measures how
consistently the gradient points one way: about 1 for one observation,
about 0.8 for random signs, growing like sqrt(count) when consistent.

**The swap test** (`seam/swap_test.py`). From the evidence, a quadratic
model of the loss as a function of the edge weight gives:

* the gain of installing a shadow at its best weight (capped at the
  typical weight of the target's live edges), and
* the cost of removing a live edge (its weight squared times the
  curvature, over 2).

Both are divided by how long the evidence was collected. A row swaps its
weakest live edge (never a fixed first slot, and only one with at least
2 checks of evidence) for its best shadow when the shadow's gain per
check exceeds the edge's cost per check and the shadow is statistically
significant (gradient at least 2 standard errors from zero, `rw_t0`). One
swap per row per check (`rw_max_swaps`). The new edge is installed at
that capped weight with zero momentum; its optimizer (EdgeAdam,
`TRAINING.md`) takes its second moment from the running statistics of
its row and its target, so its first update is not oversized. The
allowance to swap follows a half cosine from 1 at the start to 0 at 75%
of the run (`rw_swap_end`); a per-row random coin decides each check.

**The wiring freeze (optional).** Once the allowance is 0 no check can
swap again, so everything that only serves a swap can be dropped at the
first step past that point: the shadows, their evidence, the nomination
buckets and the checks themselves, for every table. None of it feeds the
forward pass or the weight updates, so training continues as it would
have with it (checked: every layer's output is bit for bit the same, and
the gradients differ only by the GPU's own run-to-run noise); what
changes is memory, speed and checkpoint size in the last quarter of the
run. `train/train.py` does this by default. The two released models were
trained without it (they kept the bookkeeping, and kept running checks
that could no longer swap, to the end), and the training scripts in
`scripts/` keep it off with `SEAM_POSTFREEZE_REF=1`, so that a rerun
follows the released runs exactly.
*In the code:* `seam/wiring_freeze.py` (called from `train/train.py` at
the top of a step; a checkpoint written after the freeze is recognised
on load by the gate wiring it carries, `blocks.<l>.adj`).

**Nomination** (`seam/rw_race.py`). Each row has 24 buckets (`gate_props`;
32 for the drive table, the push table and `W_Q`). For every token, each
target j that was selected gets a random draw E_j (exponential), and its
score is |gradient at j| / E_j; each active row offers every untracked
target into bucket hash(j), and each bucket keeps the highest score it is
offered. Over one 32-step window, a bucket ends up holding target j with
probability proportional to how often, and with how much gradient, j was
active together with the row. The bucket hash changes every window. For
the push table a row is a kept neuron and its candidates are the outputs
the gate selected at that position.

**Admission and grace.** At each check, after the swap test: nominees the
row already tracks are dropped; every shadow whose evidence is weak
(`|ev| / sqrt(ev2)` below 1) and that is past its grace period is replaced
by the best remaining nominee (the gate also always replaces its 2
weakest shadows). A new
shadow starts with no evidence and cannot be replaced for 32 steps
(`rw_grace_steps`), so it has time to be measured.

**Prices: keeping in-degrees in shape** (`seam/rw_price.py`). Each
target of a priced table carries a price, computed at each check from
how many live edges point at it (its in-degree) compared with a wanted
in-degree. A swap that moves an edge from target o to target n then
needs its predicted gain to beat the dropped edge's cost by the factor
exp(price_n - price_o) instead of 1, and a shadow on an over-used target
needs proportionally stronger evidence to count as significant. Prices
re-order and re-threshold candidates; they never let an insignificant
one through. With `rw_price_beta` = 2 a target's price is

    price_t = 2 x log((in-degree_t + 1) / (wanted_t + 1)),   at most 8 nats

Two forms of "wanted" are used:

* **Zipf** (`rw_price_kind` = "zipf", `rw_price_s` = 1), on the drive
  table, the gate and `W_Q` (`rw_price_tables` = "a1,gate,wq"): the
  target ranked r-th by current in-degree is wanted at a share
  proportional to 1/r of the table's edges, and prices are kept at or
  above 0, so only over-use is priced. Only the shape of the profile is
  asked for: which targets become the large ones is left to the model,
  and a table whose profile already has the shape pays nothing.
* **Flat** (`push_price_kind` = "util"), on the push table only: every
  target is wanted at the mean in-degree, and the price may be negative
  (down to -8), which makes a swap onto an under-used target easier
  (though never below the usual significance bar). On top of that the push table
  has a hard cap (`push_indeg_cap` = 32): a swap onto a feature that
  already receives 32 push edges in that layer is refused, and swaps in
  the same check are admitted in a fixed row order only while the target
  has room, so no feature ever exceeds 32.

**Free targets only.** The gate's targets other than its fixed first
slot, and every push target, must be free features (`gate_free_only`,
`push_free_only`): nominees that are token or category features are
discarded before admission, and a shadow on one is never promoted.

**Per table.**

| table | rows | live edges per row | tracked (live + shadows) | evidence comes from | in-degree control |
|---|---|---|---|---|---|
| gate `adj` | all 1,179,648 [294,912] features | 8 (the first fixed) | 32 | the MLP's gate votes | Zipf prices; free targets only |
| drive table `a1s` | all features | 128 | 256 | the gradient of the neurons a feature drives | Zipf prices |
| push table `push_b` | the 4,096 neurons | 32 | 64 | the gradient of the outputs the pushes land on (h_n times dLoss/dz_j at selected outputs j) | flat prices, at most 32 per target; free targets only |
| `W_Q` | the 131,072 [32,768] core features | 16 (the first fixed) | 64 | the gradient of the query coefficients (4.7) | Zipf prices |

For the drive and push tables the nomination runs on 2 of every 8
micro-batches (`sm_race_every`); the evidence on all of them.

**Every GPU must agree.** Training runs on several GPUs (ranks), and the
standard tool for multi-GPU training (DDP) averages gradients but never
re-synchronizes the wiring. So every rank must make exactly the same
rewiring decision from exactly the same numbers. The evidence and the
nomination samples are combined across ranks just before each decision;
which rows are checked, and the random coins, are computed from (row,
step) by integer hashing; prices and the cap are computed from integer
edge counts of the wiring itself; nothing in a decision may depend on
the order of floating-point additions. `bench/rank_check.py` tests this,
and `--sync-check-every` stops a run if ranks ever differ.

**In the code:** `seam/gate_rewire.py` and `model._gate_rewire_step`
(gate), `seam/sm_rewire.py` and `kernels/cuda/sm_track.cu` (drive table),
`seam/push_mlp.py` (`refresh`: push table, cap, free-only filter),
`seam/qk_rewire.py` (`W_Q`), `seam/swap_test.py`, `seam/rw_race.py`,
`seam/rw_price.py` (prices).
## 9. Parameters

Learnable parameters of the two released models (12 layers each):

| | language model | code model |
|---|---|---|
| drive weights `g1s` (`m` x 128 per layer) | 1,812M | 453M |
| output matrix `W_U` (vocabulary x 8,192; GPT-2's vocabulary padded to 50,304 rows) | 412M | 17M |
| gate weights `gadj` (`m` x 8 per layer) | 113M | 28M |
| workspace vectors `E`, `R` (2 x `m_core` x 128, shared by all layers) | 34M | 8M |
| normalization gains (2 x `m` per layer, plus the final one) | 29M | 7M |
| `W_Q` weights (`m_core` x 16 per layer) | 25M | 6M |
| push weights `push_w` (4,096 x 32 per layer) | 1.6M | 1.6M |
| value weights `v_diag` (`m_core` per layer) | 1.6M | 0.4M |
| embedding values (vocabulary x 19) | 1.0M | 0.04M |
| workspace matrices `A_l` (128 x 128 per layer) | 0.2M | 0.2M |
| small: `A`, `W_out`, `W_pos`, decay head, scales, copy readout | < 0.01M | < 0.01M |
| **total** | **2,430M** | **522M** |

The drive table is most of the model (75% of the language model, 87% of
the code model). The gate and drive tables have a row for every id, of
which eight in nine are attention features. `SeamConfig.analytic_param_count`
computes these totals and the model checks them at construction.

## 10. Learning the token categories (meta features)

Which categories a token belongs to (section 2) is learned during
training, by the rule of this section. Nothing is taken from another
model.

### 10.1 The layout

* 2,048 [128] core ids are **meta features** ("metas"), shuffled in among the
  token ids. There is one level of categories.
* A token switches on its own feature and **up to 18 metas**
  (`embed_meta_k`), each with a positive learned value. A value that the
  optimizer drives to zero is clamped there: zero means absent.
* Which metas a token has, its **memberships**, is a table with one row
  of 18 slots per token. A membership is either **on trial** or
  **established**, and a row holds at most 16 established ones
  (`meta_keep`), so there is always room to try something new.
* The table starts almost empty: meta number a has one member, the a-th
  most frequent token of the training data (its *seed*), so that every
  meta means something definite ("behaves like this token") from the
  first step.

Everything downstream is unchanged: a meta is an ordinary core feature
with its own gate, neuron and query connections, and attention can carry
it to later positions under a head label.

### 10.2 What is different from the other tables

Section 8's rule learns the wiring of every other table in three steps:
find candidates (nomination), measure them without connecting them (a
shadow collects evidence as if it were connected with weight 0), and
swap a measured candidate for the row's weakest live edge when the swap
test says so. The first two steps do not carry over:

* **Finding candidates.** Nomination samples targets that were active
  together with the row. Here the row is "the token is v" and the target
  is "meta a is in this position's stream", and at a position holding v
  the metas in the stream are exactly v's own. A meta that v lacks is
  never present there, so it is never sampled. Section 10.3 describes
  what is used instead.
* **Measuring without connecting.** A meta at value zero is absent from
  the stream, and an absent feature has no gradient worth the name. So a
  candidate cannot be measured as a shadow; it has to be tried for real,
  at a positive value, for a while.

The third step is the swap test itself, with "live edge" read as
"established membership" and "shadow" read as "membership on trial"
(section 10.4).

### 10.3 Which memberships to try: the evidence

What does exist for a meta the token lacks is a gradient at the places
the meta's own connections lead to. The readout's input (section 7) has
one at every position: write `r_t` for the gradient of the loss with
respect to the vector the readout multiplies by `W_U` (section 7) at
position t. And the copy of a meta in an attention slot has one wherever
that copy is present.

Three quantities are collected for every (token v, meta a) pair, each
summed over the occurrences of v. They are called *sources* and named by
letters (`meta_src`):

* **a: through the meta's readout code.** If meta a were switched on at
  position t, the readout's input would move along a's parity code
  `phi_a` (section 7), and the loss would change in proportion to
  `<r_t, phi_a>`. Summed over the positions holding v, this says whether
  what a currently predicts points at the next tokens the model is
  missing after v.
* **c: company in the context window.** Layer 0's positional heads
  (section 4.3, step 1) add a feature up over the last 32 positions.
  Where the copy "(a, head h)" is among the proposals at position t, it
  has a real gradient, and because the proposal is a plain sum, every
  token w that sat s positions back gets `W_pos[h, s]` times that
  gradient as evidence for joining a. Nothing is modelled here; it is the
  usual rule one step downstream, and it favours metas whose members
  occur near the token.
* **s: wanting the same thing as the members.** For each token keep the
  sum of `r_t` over its occurrences: a vector as wide as the readout's,
  saying which way
  the loss wants the readout's input moved after that token. A shared
  feature moves the readout input of all its members along one
  direction, so it pays for tokens whose vectors point the same way. The
  score is the cosine between v's vector and the summed vectors of a's
  current members (each scaled by 1 / sqrt(count + 1), so a member counts
  by how much evidence it has).

**Turning sums into scores.** The same token v is scored against all
2,048 [128] metas, and almost all of them have nothing to do with v. So v's
own row of 2,048 [128] numbers shows what "unrelated" looks like for v, and a
score is expressed as a distance from the row's median in units of the
row's spread (the half-width between its 16th and 84th percentiles).
This needs no model of the noise, and it stays calibrated however often
the token occurs: the largest of 2,048 unrelated scores comes out near
3.5 (in the language model). Before that, each source has subtracted what every token would get
("everyone wants meta a" is a bias, not a membership). Sources a and c
are added with scales fitted to the true gradient of existing
memberships (the backward pass has it for free) and standardized
together; s is standardized on its own; the two standardized scores are
added and divided by the square root of 2, so that the sum of unrelated
scores keeps the same spread.

All three sources look at the prediction made right after the token, or
at its near neighbourhood. They do not see what a later position, many
tokens on, would gain from the token carrying a meta.

### 10.4 The check: a trial, then the swap test

**The two sums.** A membership is an ordinary learned value, so the
backward pass gives it a gradient at every occurrence of its token. As
for every tracked edge in section 8, two running sums are kept per
membership: `G`, the sum of that gradient, and `F`, the sum of its
square. Both fade by 10% per check (`meta_decay`). A negative `G` says
the loss wants the value larger. `-G / sqrt(F)` says how consistently:
it counts standard errors, like `|ev| / sqrt(ev2)` in section 8. And as
in the swap test, the two sums give a quadratic model of the loss as a
function of the value w near its current value v:

    loss(w) = loss(v) + G (w - v) + F (w - v)^2 / 2

Every 8 steps (`meta_every`), between steps, each token's row is
checked:

1. **Nominate.** Take the meta with the largest score (section 10.3)
   that the token does not have. If the score is at least 4
   (`meta_z0`), it joins the row **on trial**: at 0.4 x the token's own
   value (`meta_e0`), in a free slot. It cannot be removed or replaced
   for 32 steps (`meta_grace`, the grace period of section 8), and the
   token's evidence restarts, so that its next nominee is judged after
   the model has adapted to this one. If the row has no free slot, the
   nominee may take the slot of a membership on trial that is past its
   32 steps and whose own gradient does not ask for it (less than 1
   standard error towards "larger"), the weakest first; this is how
   section 8 replaces a useless shadow by a nominee. A nominee never
   takes the place of an established membership. At most one nominee
   per token per check (`meta_admit`), at most 64 new members per meta
   per check (`meta_cap`, largest scores first), and no meta beyond 768
   members (`meta_size_cap`).
2. **Promote, by the swap test.** A membership on trial, past its 32
   steps, whose gradient says "larger" by at least 2 standard errors
   (`meta_t0`; the swap test's significance threshold) is a candidate
   for promotion. Its *gain* is what the quadratic model says it is
   worth: what it already saves at its trial value, plus what growing it
   to its best value would still save. The row's best candidate becomes
   established if the row has fewer than 16 established memberships.
   If it has 16, the candidate is compared with the established
   membership that the model says is cheapest to remove (cost: its value
   squared times `F`, over 2, the swap test's cost of removing a live
   edge), and the two swap if the gain is larger than that cost. A
   promoted membership is set to the model's best value (not above the
   larger of its trial value and the row's mean value), and its
   optimizer state restarts.
3. **Remove.** A membership on trial, past its 32 steps, whose gradient
   says "smaller" by at least 2 standard errors is removed. So is any
   membership whose value the optimizer has driven to zero. An
   established membership leaves in no other way than these: by a swap
   (step 2) or at value zero.

So the evidence of section 10.3 only decides what to try; whether a
trial succeeds is decided by the gradient of the membership itself, with
the same model and the same thresholds as the rest of the wiring.

Two things differ from section 8 and cannot be removed. Candidates come
from the scores of section 10.3 instead of a sample of what was active
together (section 10.2). And a trial runs at a positive value, so it
changes the model while it is measured: a shadow is free, a trial is
not. For that reason the gain of a trial is read from its gradient at
the trial value and the curvature `F` is counted only as a cost of
growing it further; using `F` to extrapolate a new membership down to
zero would overstate what it is worth.

Nothing happens before step 96 (`meta_start`): in the first steps every
token's error looks like the commonest tokens', and a few metas would
sweep up half the vocabulary. Nominations wind down along the same half
cosine as the other tables' rewiring.

With several GPUs, the evidence is added up across them, one GPU decides,
and the new table is sent to all (section 8, "Every GPU must agree").

**In the code:** `seam/meta_rewire.py` (evidence, scores, the check),
`seam/embedding.py` (`build_learned_tables`), `seam/model.py` (`embed`:
the per-occurrence gradient hook), `train/train.py` (`--embed-metas`,
`--meta-*`; `TRAINING.md` lists every setting).
## 11. Rules that define the model

These hold everywhere, and the tests enforce them.

* A stream is sorted by id and never holds the same id twice.
* Ties: exact ties go to the smaller id, except chunk-boundary eviction
  (magnitudes rounded to fp32 first, then the value id) and the wide
  selections of attention (earliest candidate; such ties are almost
  always zero-valued candidates, which count as absent).
* Causality: changing the token at position t changes nothing at earlier
  positions, bit for bit.
* The slow reference implementations (the oracles in `seam/heads.py` and
  `seam/reference/`) define what the model computes. Every fast kernel
  is tested against them: the same chosen features exactly, the same
  values up to fp32 rounding, gradients included.
* The following settings define what the model computes; they are
  stored in every checkpoint, and a change to any of them is a different
  model, not a faster implementation of the same one: the sizes `pool`,
  `nu`, `qk_k`, `kv_cap`, `kv_evict_every` (chunk size), `mlp_delta`,
  `sm_delta`, `sm_ncap`, `sm_nh`, `push_c`, `ws_rank`, `unembed_d`, the
  MLP's output form (`mlp_out`), the head settings (`attn_heads`,
  `m_core`, `m_head`, `pos_window`, `pos_k`, `pos_out`, `out_kv`,
  `out_kc`, `q_floor`, `head_attn_in`), `evict_dump`, the embedding
  (`embed_win`, `embed_order`, `embed_metas` and every `meta_*` setting
  of section 10), the starting wiring (`gate_adj_init`, `qk_adj_init`,
  `sm_a1_init`), the rewiring rules (`rw_*` including the prices,
  `push_price_kind`, `push_indeg_cap`, `gate_free_only`,
  `push_free_only`, `rewire`, `sm_race_every`, admission, grace), which
  selections rank by the signed value (`pos_sel`), and every tie rule.

## 12. Other options in the code

The program has switches for configurations the released models do not
use. They are kept because the tests compare against some of them; this
document does not describe them further, and none of them is needed to
reproduce the released models.

* A single-channel attention without heads (`--attn-heads 0`, the
  program's default; the single-channel path of `seam/attention.py`, a
  file whose decay, chunk-boundary eviction and densify helpers the head
  attention and the readout also use), with separately chosen keys
  and queries and an embedding of the last few tokens (`--embed-win`).
* A *read table* in place of the push table (`--mlp-out read`, the
  program's default): each output feature reads a fixed number of
  neurons.
* Other value scores and decays for attention (`--value-sel wv`, the
  program's default, or `top`; `--rho-mode layer`).
* Power-law starting wiring (`--gate-adj-init powerlaw`, the program's
  default for the gate and `W_Q`; `--sm-a1-init powerlaw`;
  `--adj-strata`).
* Other rules for the token categories (the `--meta-*` switches that
  `TRAINING.md` does not list).

Because several of these are the program's defaults, a run started by
hand must pass every flag of the recipe (`TRAINING.md`); the scripts in
`scripts/` do.
