"""Packed code tables: the model holds its parity codes only as [m, d/32]
int32 bit tables. Contract: identical bits to what pack_sign_table extracts
from the float table, and the model's tables are exactly packed_table of
its persisted seed matrices."""

from __future__ import annotations

import torch

from conftest import tiny_cfg
from seam import hash as seam_hash


def test_packed_table_bits_match_float_packing():
    m, d, r = 1000, 96, 10          # m deliberately NOT a power of two
    M = seam_hash.sample_M(5, d, r, m=m)
    bf16 = seam_hash.sign_table(M, m)
    from seam.kernels.densify import pack_sign_table
    assert torch.equal(seam_hash.packed_table(M, m), pack_sign_table(bf16))


def test_unpack_rows_inverts_packing():
    m, d, r = 512, 64, 9
    M = seam_hash.sample_M(7, d, r, m=m)
    bf16 = seam_hash.sign_table(M, m)
    packed = seam_hash.packed_table(M, m)
    ids = torch.tensor([[0, 1, 511, 77], [3, 3, 100, 256]])
    assert torch.equal(seam_hash.unpack_rows(packed, ids), bf16[ids])


def test_model_tables_are_packed_from_persisted_seeds():
    from seam.model import SeamModel
    cfg = tiny_cfg(unembed_d=128)
    model = SeamModel(cfg)
    assert model.phi_table.dtype == torch.int32
    assert model.phi_table.shape == (cfg.m, cfg.d // 32)
    assert model.sign_table.shape == (cfg.m, 128 // 32)
    assert torch.equal(model.phi_table,
                       seam_hash.packed_table(model.hash_M_phi, cfg.m))
    assert torch.equal(model.sign_table,
                       seam_hash.packed_table(model.hash_M, cfg.m))
    sd = model.state_dict()
    assert "hash_M" in sd and "hash_M_phi" in sd
    assert "phi_table" not in sd and "sign_table" not in sd
