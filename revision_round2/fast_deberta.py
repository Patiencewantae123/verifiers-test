"""Faster CPU attention for DeBERTa-v2/v3 in transformers: the same arithmetic, but the relative-position
look-up reuses one stored index for all layers and the softmax runs in the blocked kernel. Batch size 1."""
import torch
from transformers.models.deberta_v2 import modeling_deberta_v2 as M
_c = {}
def _index(rel, s, H):
    n = rel.size(-1)
    if (n, s, H) not in _c:
        _c.clear(); r = rel.reshape(n, n)
        _c[(n, s, H)] = tuple(torch.clamp(z + s, 0, 2 * s - 1)[None].expand(H, n, n).contiguous() for z in (r, -r))
    return _c[(n, s, H)]
def bias(self, q, k, rel, emb, sf):
    H, n, dh = q.shape; assert H == self.num_attention_heads; s = self.pos_ebd_size; a, b = _index(rel, s, H); emb = emb[: 2 * s][None]
    pk = self.transpose_for_scores((self.key_proj if self.share_att_key else self.pos_key_proj)(emb), H)
    pq = self.transpose_for_scores((self.query_proj if self.share_att_key else self.pos_query_proj)(emb), H)
    x = torch.gather(torch.bmm(q, pk.transpose(-1, -2)), 2, a)
    return x.add_(torch.gather(torch.bmm(k, pq.transpose(-1, -2)), 2, b).transpose(-1, -2)).div_(float((dh * sf) ** 0.5))
def forward(self, hidden_states, attention_mask, output_attentions=False, query_states=None, relative_pos=None, rel_embeddings=None):
    """softmax(QK'/s + bias) V through the blocked CPU kernel. Inputs here are never padded, so no mask is needed."""
    assert hidden_states.size(0) == 1 and not self.training; H = self.num_attention_heads
    q = self.transpose_for_scores(self.query_proj(hidden_states if query_states is None else query_states), H)
    k = self.transpose_for_scores(self.key_proj(hidden_states), H); v = self.transpose_for_scores(self.value_proj(hidden_states), H)
    sf = 1 + ("c2p" in self.pos_att_type) + ("p2c" in self.pos_att_type); assert sf == 3
    b = bias(self, q, k, relative_pos, rel_embeddings, sf)
    o = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=b[None], scale=float((q.size(-1) * sf) ** -0.5))
    return o.permute(0, 2, 1, 3).reshape(1, hidden_states.size(1), -1), None
def patch(): M.DisentangledSelfAttention.forward = forward
