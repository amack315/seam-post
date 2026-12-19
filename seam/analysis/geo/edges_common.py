"""The edge interface shared by the three models (SEAM, GPT-2 small, the weight-sparse baseline).

NODES are a model's privileged coordinates: input tokens, residual channels where the basis is privileged (SEAM's
feature ids; the weight-sparse model's channels; NOT GPT-2's residual), MLP neurons, and output scores (logits). A
LAST-HOP EDGE runs from one node to one output score: the node's push on that score, computed inside the forward
from the forward's own values, through whatever lies between them that is linear and not privileged (normalisation
with its scale frozen at the forward's own value, the output matrix, one attention head with its pattern frozen).

An edge is (etype, key): etype a short string, key a tuple of ints (one row of a LongTensor of keys). Two edits:
  CUT   (etype, key)                    remove the edge's push wherever its node is active;
  SWAP  ("sw:" + etype, key + (b,))     exchange the node's push on the edge's output token a with its push on
                                        token b, wherever the node is active: score(a) += c(u->b) - c(u->a), score(b)
                                        += c(u->a) - c(u->b).
A CUT SET is a list of edits. Every evaluation takes a LIST of cut sets and returns one result per cut set (S =
len(cutsets)), so that many cut sets run in one batched forward, row r of the batch carrying cut set r.

Loss used for attribution and selection: the first-token multiple-choice cross-entropy of models.py (the right
answer's first token against the options' distinct first tokens, at the prompt's last position), summed over the
items / n.
"""
from __future__ import annotations

import numpy as np


class Edges:
    """Edge API over one loaded model (models.load_model's object, attribute .m)."""

    kind: str = ""

    def __init__(self, m):
        self.m = m

    def attribute(self, items, keys: dict | None = None, pool: int = 2000) -> dict:
        """First-order estimate, per edge, of the RISE of the items' loss when that edge alone is cut:
        score = - sum over positions of (the edge's push) x dLoss/d(its output score); positive = cutting it raises
        the loss. keys None: for every etype, the `pool` edges with the LARGEST score among those active on the items.
        keys = {etype: LongTensor [n, w]}: score exactly those edges (0 if inactive).
        Returns {etype: (keys LongTensor [n, w] on CPU, scores FloatTensor [n] on CPU)}."""
        raise NotImplementedError

    def target_token(self, etype: str, keys) -> "torch.Tensor":
        """[n] LongTensor: the output token each edge of this etype ends at."""
        raise NotImplementedError

    def describe(self, etype: str, key) -> str:
        """Human-readable name of one edit (e.g. "L11 neuron 1736 -> logit ' Paris' SWAPPED with ' Tokyo'")."""
        return f"{etype}{tuple(int(k) for k in key)}"

    def first_token_p(self, items, cutsets: list) -> np.ndarray:
        """[S, n]: probability of the right answer's first token among the options' first tokens."""
        raise NotImplementedError

    def score(self, items, cutsets: list):
        """(pn [S, n], ok [S, n]): whole-answer multiple choice (the right option's share; whether it ranks first)."""
        raise NotImplementedError

    def token_loss(self, seqs, masks, cutsets: list) -> np.ndarray:
        """[S]: mean next-token loss over the positions of `seqs` (token-id lists starting with the start token)
        where `masks` is 1 (mask[t] = 1 scores the prediction OF token t)."""
        raise NotImplementedError


def ce_from_p(p: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p, 1e-9, 1.0))
