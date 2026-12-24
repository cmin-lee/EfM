"""Modules vendored from the official WorldParticle code (https://github.com/WorldParticle/WorldParticle, commit b8e37b8,
MIT license, see LICENSE in this folder).

Changes from the official code: relative import paths, ATTN_IMPL defaults to PyTorch's scaled-dot-product attention
(flash_attn is optional), and a fix in `freqs_to_cos_sin` (rope.py, marked [efm]): the official version keeps only the
first half of the [x, x, y, y, z, z] angle layout, so the z coordinate never entered the rotary embedding.
"""
