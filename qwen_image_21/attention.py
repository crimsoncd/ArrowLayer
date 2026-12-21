from typing import Any

import torch
import torch.nn.functional as F
import torch.utils.checkpoint


def _patch_flex_attention_backward_config() -> None:
    """Force the default flex-attention backward config to use ``num_warps=4``.

    torch 2.6 returns a default backward config with ``num_warps=8`` for
    ``head_dim=128`` on A100/H100, but the Inductor lowering skips every
    ``num_warps=8`` config (workaround for pytorch/pytorch#141603), which leaves
    no valid kernel choices and raises ``NoValidChoicesError``.
    """
    try:
        import torch._inductor.lowering  # noqa: F401  (avoids a partial-init import cycle)
        from torch._inductor.kernel import flex_attention as _inductor_flex_attention
    except Exception:
        return
    original = getattr(_inductor_flex_attention, "_get_default_config_bwd", None)
    if original is None or getattr(original, "_qwen21_patched", False):
        return

    def _get_default_config_bwd(query):
        block_q, block_kv, num_warps, num_stages = original(query)
        if num_warps == 8:
            num_warps = 4
        return block_q, block_kv, num_warps, num_stages

    _get_default_config_bwd._qwen21_patched = True
    _inductor_flex_attention._get_default_config_bwd = _get_default_config_bwd


try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention as _flex_attention

    _compiled_flex_attention = torch.compile(_flex_attention)
    _patch_flex_attention_backward_config()
    FLEX_ATTN_AVAILABLE = True
except Exception:
    BlockMask = None
    create_block_mask = None
    _compiled_flex_attention = None
    FLEX_ATTN_AVAILABLE = False


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Any | None = None,
    use_flex: bool = False,
    score_mod: Any | None = None,
) -> torch.Tensor:
    """Run attention on `[B, S, H, D]` tensors via FlexAttention or PyTorch SDPA."""
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)

    if use_flex or score_mod is not None:
        if not FLEX_ATTN_AVAILABLE:
            raise RuntimeError("FlexAttention is not available in this PyTorch installation.")
        out = _compiled_flex_attention(query=q, key=k, value=v, block_mask=attn_mask, score_mod=score_mod)
    else:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

    return out.transpose(1, 2)


def _create_custom_forward(module: torch.nn.Module):
    def custom_forward(*inputs, **kwargs):
        return module(*inputs, **kwargs)

    return custom_forward


def gradient_checkpoint_forward(
    module: torch.nn.Module,
    use_gradient_checkpointing: bool,
    use_gradient_checkpointing_offload: bool,
    *args,
    **kwargs,
):
    """Run `module` with optional activation checkpointing and CPU activation offloading."""
    if use_gradient_checkpointing_offload:
        with torch.autograd.graph.save_on_cpu():
            return torch.utils.checkpoint.checkpoint(
                _create_custom_forward(module),
                *args,
                use_reentrant=False,
                **kwargs,
            )
    if use_gradient_checkpointing:
        return torch.utils.checkpoint.checkpoint(
            _create_custom_forward(module),
            *args,
            use_reentrant=False,
            **kwargs,
        )
    return module(*args, **kwargs)

