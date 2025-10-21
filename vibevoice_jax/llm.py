import dataclasses
import os
import json
from pathlib import Path
import math
from functools import partial
from typing import Callable, Any
from collections import OrderedDict as odict

import jax
import jax.numpy as jnp
from jax import tree_util
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel as splash,
)
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_mask as mask_lib,
)
from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as P, auto_axes, reshard
from jax.experimental.array_serialization import pytree_serialization as ser
from transformers import PreTrainedTokenizerFast, AddedToken

AxisName = str | tuple[str, ...] | None
Axes = tuple[AxisName, ...]

# Expected physical mesh axis names:
# x - batch
BATCH_AXIS_NAME = None


@dataclasses.dataclass
class ShardingRules:
    """Mapping from logical data axes to physical mesh axes."""

    batch: AxisName = BATCH_AXIS_NAME
    # Model axes - no sharding
    vocab_in: AxisName = None
    vocab_out: AxisName = None
    act_embed: AxisName = None
    sequence: AxisName = None
    kv_heads: AxisName = None
    q_heads: AxisName = None
    head_dim: AxisName = None


def logical_to_physical(
    logical: Axes, rules: ShardingRules
) -> jax.sharding.PartitionSpec:
    """Translate logical to physically sharding."""
    if not logical:  # handles None or empty tuple
        return P()
    spec = [getattr(rules, axis) if axis is not None else None for axis in logical]
    # `spec` may contain tuples, flatten to check that `spec` maps each physical mesh axis to at most one logical array
    # axis.
    flat_axes = jax.tree.leaves(spec)
    if len(set(flat_axes)) != len(flat_axes):
        raise ValueError(
            f"Colliding physical axes from translating logical spec {logical} -> {spec}"
        )
    return P(*spec)


def logical_to_sharding(
    logical: Axes, mesh: jax.sharding.Mesh, rules: ShardingRules
) -> jax.sharding.Sharding:
    """Returns the sharding for a given sequence of logical array dimensions (i.e. the logical shape of an array)."""
    return jax.sharding.NamedSharding(mesh, logical_to_physical(logical, rules))


def jax_pytree_struct(cls, meta_fields: tuple = ()):
    """jax.tree_util.register_dataclass wrapper that automatically infers data_fields."""
    if not dataclasses.is_dataclass(cls):
        cls = dataclasses.dataclass(cls)
    all_fields = tuple(f.name for f in dataclasses.fields(cls) if f.init)
    data_fields = tuple(f for f in all_fields if f not in meta_fields)
    return tree_util.register_dataclass(
        cls, data_fields=data_fields, meta_fields=meta_fields
    )


jax_static = lambda cls: tree_util.register_static(dataclasses.dataclass(cls))


@jax_static
class Config:
    embed: int
    ffw_size: int
    q_heads: int
    kv_heads: int
    num_layers: int
    head_dim: int
    vocab_size: int
    max_seq_len: int
    causal: bool
    use_prefill_attn_kernel: bool
    use_decode_attn_kernel: bool
    dtype: "jnp.dtype" = jnp.bfloat16
    # sharding
    rules: ShardingRules = dataclasses.field(default_factory=ShardingRules)
    mesh: jax.sharding.Mesh | None = None
    # Qwen 2.5 RoPE configuration
    rope_theta: float = 1000000.0


def hf_to_jax_config(hf_config: Any | dict[str, Any]) -> "Config":
    _get = (
        lambda x, k, default=None: getattr(x, k, default)
        if hasattr(x, k)
        else x.get(k, default)
    )

    # Calculate head_dim from hidden_size and num_attention_heads
    hidden_size = _get(hf_config, "hidden_size")
    num_attention_heads = _get(hf_config, "num_attention_heads")
    head_dim = hidden_size // num_attention_heads

    return Config(
        embed=hidden_size,
        ffw_size=_get(hf_config, "intermediate_size"),
        q_heads=num_attention_heads,
        kv_heads=_get(hf_config, "num_key_value_heads"),
        num_layers=_get(hf_config, "num_hidden_layers"),
        head_dim=head_dim,
        vocab_size=_get(hf_config, "vocab_size"),
        max_seq_len=128,
        dtype=jnp.bfloat16,
        causal=True,
        use_prefill_attn_kernel=False,
        use_decode_attn_kernel=False,
        rope_theta=_get(hf_config, "rope_theta", 1000000.0),
    )


def load_config(config_path: str | os.PathLike[str] | Path) -> "Config":
    return hf_to_jax_config(json.loads(Path(config_path).read_text()))


def load_tokenizer(
    tokenizer_path: str | os.PathLike[str] | Path,
    tokenizer_config_path: str | os.PathLike[str] | Path,
) -> PreTrainedTokenizerFast:
    config = json.loads(Path(tokenizer_config_path).read_text())
    config = {
        k: AddedToken(**v) if isinstance(v, dict) and str(k).endswith("token") else v
        for (k, v) in config.items()
    }
    config["added_tokens_decoder"] = {
        int(k): AddedToken(**v)
        for (k, v) in config.get("added_tokens_decoder", dict()).items()
    }
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path), **config)

    # Add VibeVoice-specific special tokens
    special_tokens = {
        "additional_special_tokens": [
            "<|vision_start|>",  # Speech start
            "<|vision_end|>",  # Speech end
            "<|vision_pad|>",  # Speech diffusion pad
        ]
    }
    tokenizer.add_special_tokens(special_tokens)

    return tokenizer


def get_special_token_ids(tokenizer: PreTrainedTokenizerFast) -> dict[str, int]:
    """Get VibeVoice-specific special token IDs from tokenizer."""
    return {
        "speech_start_id": tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        "speech_end_id": tokenizer.convert_tokens_to_ids("<|vision_end|>"),
        "speech_diffusion_id": tokenizer.convert_tokens_to_ids("<|vision_pad|>"),
        "eos_id": tokenizer.eos_token_id,
        "pad_id": tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else -100,
    }


@partial(jax_pytree_struct, meta_fields=("shape", "logical_axes", "initializer"))
@dataclasses.dataclass(frozen=True)
class ArrayInfo:
    shape: tuple[int, ...]
    dtype: "jnp.dtype"
    logical_axes: tuple
    initializer: Callable | None = None


# module reload friendly isinstance check
is_type = lambda x, cls: (type(x).__name__ == cls.__name__) and (
    type(x).__module__ == cls.__module__
)
is_param = lambda x: is_type(x, ArrayInfo)
which_platform = lambda cfg: cfg.mesh.devices.reshape(-1)[0].platform
_count_left_padding = lambda ids, pad_id=0: auto_axes(
    lambda ids: jnp.sum(jnp.cumsum(ids != pad_id, axis=-1) == 0, axis=-1),
    out_sharding=P(None),
)(ids)
_length_minus_right_padding = lambda segment_ids: auto_axes(
    lambda segment_ids: jnp.sum(
        jnp.cumsum(jnp.flip(segment_ids != 0, -1), axis=-1) > 0, -1
    ),
    out_sharding=P(None),
)(segment_ids)


@partial(jax.jit, static_argnames=("abstract", "shardings"))
def _init_leaves(key, abstract, shardings):
    @partial(jax.jit, out_shardings=shardings)
    def _init_fn(key):
        num_leaves = len(
            jax.tree.leaves(abstract, is_leaf=is_param)
        )  # one new RNG key per tensor
        key_iter = iter(jax.random.split(key, num_leaves))
        return jax.tree.map(
            lambda info: info.initializer(next(key_iter), info.shape, info.dtype),
            abstract,
            is_leaf=is_param,
        )

    return _init_fn(key)


class _Init:
    @classmethod
    def abstract(cls, cfg: Config, *args, **kw):
        raise NotImplementedError

    @classmethod
    def shardings(cls, cfg: Config, *args, **kw):
        abstract = cls.abstract(cfg, *args, **kw)
        return jax.tree.map(
            lambda info: logical_to_sharding(info.logical_axes, cfg.mesh, cfg.rules),
            abstract,
            is_leaf=is_param,
        )

    @classmethod
    def init(cls, key: jax.Array, cfg: Config, *args, **kw):
        """Returns a pytree of randomly-initialized jax.Arrays corresponding to abstract()."""
        abstract = cls.abstract(cfg, *args, **kw)
        shardings = jax.tree.map(
            lambda info: logical_to_sharding(info.logical_axes, cfg.mesh, cfg.rules),
            abstract,
            is_leaf=is_param,
        )
        abstract_leaves, abstract_struct = jax.tree.flatten(abstract, is_leaf=is_param)
        shardings_leaves = jax.tree.leaves(shardings, is_leaf=is_param)
        return jax.tree.unflatten(
            abstract_struct,
            _init_leaves(key, tuple(abstract_leaves), tuple(shardings_leaves)),
        )


def update_slice(x: jax.Array, y: jax.Array, pos: int, update_axis: int):
    """dynamic_update_slice wrapper that handles regular arrays"""
    y = reshard(y.astype(x.dtype), jax.typeof(x).sharding.spec)
    return jax.lax.dynamic_update_slice_in_dim(x, y, pos, axis=update_axis)


@jax_pytree_struct
class Layer(_Init):
    q: jax.Array | ArrayInfo
    k: jax.Array | ArrayInfo
    v: jax.Array | ArrayInfo
    o: jax.Array | ArrayInfo
    q_bias: jax.Array | ArrayInfo
    k_bias: jax.Array | ArrayInfo
    v_bias: jax.Array | ArrayInfo
    w_gate: jax.Array | ArrayInfo
    w_up: jax.Array | ArrayInfo
    w_down: jax.Array | ArrayInfo
    attn_pre_gamma: jax.Array | ArrayInfo
    attn_post_gamma: jax.Array | ArrayInfo

    @classmethod
    def abstract(cls, cfg: Config) -> "Layer":
        _init = lambda *out_axes: jax.nn.initializers.he_normal(
            in_axis=0, out_axis=out_axes
        )
        layer = Layer(
            q=ArrayInfo(
                (cfg.embed, cfg.q_heads, cfg.head_dim), cfg.dtype, (), _init(1, 2)
            ),
            k=ArrayInfo(
                (cfg.embed, cfg.kv_heads, cfg.head_dim), cfg.dtype, (), _init(1, 2)
            ),
            v=ArrayInfo(
                (cfg.embed, cfg.kv_heads, cfg.head_dim), cfg.dtype, (), _init(1, 2)
            ),
            o=ArrayInfo(
                (cfg.q_heads, cfg.head_dim, cfg.embed), cfg.dtype, (), _init(1, 2)
            ),
            q_bias=ArrayInfo(
                (cfg.q_heads, cfg.head_dim), cfg.dtype, (), jax.nn.initializers.zeros
            ),
            k_bias=ArrayInfo(
                (cfg.kv_heads, cfg.head_dim), cfg.dtype, (), jax.nn.initializers.zeros
            ),
            v_bias=ArrayInfo(
                (cfg.kv_heads, cfg.head_dim), cfg.dtype, (), jax.nn.initializers.zeros
            ),
            w_gate=ArrayInfo((cfg.embed, cfg.ffw_size), cfg.dtype, (), _init(1)),
            w_up=ArrayInfo((cfg.embed, cfg.ffw_size), cfg.dtype, (), _init(1)),
            w_down=ArrayInfo((cfg.ffw_size, cfg.embed), cfg.dtype, (), _init(1)),
            # e convert to float32 to match PyTorch
            attn_pre_gamma=ArrayInfo(
                (cfg.embed,), jnp.float32, (), jax.nn.initializers.constant(1.0)
            ),
            attn_post_gamma=ArrayInfo(
                (cfg.embed,), jnp.float32, (), jax.nn.initializers.constant(1.0)
            ),
        )
        return layer


@jax_pytree_struct
class Weights(_Init):
    layers: list[Layer]
    embedding: jax.Array | ArrayInfo
    gamma_final: jax.Array | ArrayInfo
    lm_head: jax.Array | ArrayInfo

    @classmethod
    def abstract(cls, cfg: Config):
        layers = [Layer.abstract(cfg) for _ in range(cfg.num_layers)]
        init = lambda in_axis, out_axis: jax.nn.initializers.he_normal(
            in_axis=in_axis, out_axis=out_axis
        )
        return Weights(
            layers=layers,
            embedding=ArrayInfo((cfg.vocab_size, cfg.embed), cfg.dtype, (), init(0, 1)),
            # Final norm gamma is float32 to match PyTorch
            gamma_final=ArrayInfo(
                (cfg.embed,), jnp.float32, (), jax.nn.initializers.constant(1.0)
            ),
            lm_head=ArrayInfo((cfg.embed, cfg.vocab_size), cfg.dtype, (), init(1, 0)),
        )


@partial(jax_pytree_struct, meta_fields=("batch_size", "size", "time_axis"))
class KVCache(_Init):
    k: list[tuple[jax.Array, ...]]  # (batch_size, key_heads, max_seq_len, head_dim)
    v: list[tuple[jax.Array, ...]]  # (batch_size, key_heads, max_seq_len, head_dim)
    iter: jax.Array  # []  # sequences are right-aligned for slice update performance
    starts: (
        jax.Array
    )  # [batch_size]  # sequences are right-aligned, we need start indices
    batch_size: int = 1
    size: int = 2**30
    time_axis: int = 2

    @classmethod
    def abstract(cls, cfg: Config, batch_size: int):
        val_info = ArrayInfo(
            (batch_size, cfg.kv_heads, cfg.max_seq_len, cfg.head_dim),
            cfg.dtype,
            ("batch", "kv_heads", "sequence", "head_dim"),
            jax.nn.initializers.zeros,
        )
        cache = KVCache(
            k=[val_info for _ in range(cfg.num_layers)],
            v=[val_info for _ in range(cfg.num_layers)],
            # -1 means unintialized since iter (cursor) must be 0 <= iter < len - 1
            iter=ArrayInfo((), jnp.int32, (), jax.nn.initializers.constant(-1)),
            starts=ArrayInfo(
                (batch_size,), jnp.int32, ("batch",), jax.nn.initializers.zeros
            ),
            size=cfg.max_seq_len,
        )
        cache.batch_size, cache.size = batch_size, cfg.max_seq_len
        return cache

    def fill_len(self) -> jax.Array:
        return jnp.where(self.iter >= 0, (self.iter - self.starts) % self.size, 0)

    @property
    def buffers(self) -> tuple[jax.Array, ...]:
        return (self.k, self.v)


def segment_ids_to_positions(segment_ids):
    """Counts positions for segment ids."""

    def scan_fun(a, b):
        return ((a[0] + 1) * (a[1] == b[1]) + b[0], b[1])

    vals = (jnp.zeros_like(segment_ids), segment_ids)
    return jnp.array(
        jax.lax.associative_scan(scan_fun, vals, axis=-1)[0], dtype="int32"
    )


def _generate_pos_embeddings(
    # positions: jax.Array, features: int, min_timescale=1.0, max_timescale=16384.0
    positions: jax.Array,
    features: int,
    cfg: Config,
) -> tuple[jax.Array, jax.Array]:
    """Generate Sin/Cos for Rotary Embeddings.

    Generates sinusoids at (features//2) different timescales, where the
    timescales form a geometric series from min_timescale to max_timescale
    (max_timescale is not included, but would be the next element in the series).

    Sinusoids are evaluated at integer positions i in [0, length).

    The outputs are computed as:


    sin[b, t, j] = sin(rope_pos[b, t] / timescale[j])
    cos[b, t, j] = cos(rope_pos[b, t] / timescale[j])

    Args:
        postions: [batch, time]
        features: d_head.
        min_timescale: an optional float
        max_timescale: an optional float

    Returns:
        output_sin: a float32 Tensor with shape [length, features // 2]
        output_cos: a float32 Tensor with shape [length, features // 2]
    """
    # Forked from: flaxformer/components/embedding.py;l=592
    fraction = jnp.arange(0, features, 2, dtype=jnp.float32) / features
    timescale = cfg.rope_theta**fraction
    rotational_frequency = 1.0 / timescale
    # Must use high precision einsum here, since rounding off to a bfloat16 is catastrophic. bfloat16 rounds 257 to 256,
    # but sin(257) is very different from sin(256).
    sinusoid_inp = jnp.einsum(
        "BT,k->BTk",
        positions,
        rotational_frequency,
        precision=jax.lax.Precision.HIGHEST,
        out_sharding=P(None, None, None),
    )
    return jnp.sin(sinusoid_inp), jnp.cos(sinusoid_inp)


def apply_rotary_embedding(x, sin, cos):
    assert x.ndim == 4 and sin.ndim == 3 and cos.ndim == 3
    x1, x2 = jnp.split(x, 2, axis=-1)
    # [B, T, head_dim] -> [B, h, T, head_dim]
    sin, cos = sin[:, None, :, :], cos[:, None, :, :]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def rms_norm(x: jax.Array, gamma: jax.Array) -> jax.Array:
    """Apply RMS normalization.

    Matches PyTorch's Qwen2RMSNorm: computes in float32, casts back to input dtype.
    """
    input_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(x_f32**2, axis=-1, keepdims=True) + 1e-6)
    normalized = x_f32 / rms
    # Cast back to input dtype, matching PyTorch behavior
    return (gamma * normalized).astype(input_dtype)


def make_attention_mask(
    q_len,
    k_len,
    q_segment_ids,
    kv_segment_ids,
    q_offset,
    causal: bool,
    cache_starts: jax.Array,
):
    cache_size = kv_segment_ids.shape[-1]
    # [B, t, T]
    segment_mask = q_segment_ids[:, :, None] == kv_segment_ids[:, None, :]
    # [B, t, T] -> [B, 1, t, T]
    segment_mask = segment_mask[:, None, :, :]

    if causal:
        # [b, h, t, T]
        qk = (1, 1, q_len, k_len)
        q_positions = (
            jax.lax.broadcasted_iota(jnp.int32, qk, 2) + q_offset[:, None, None, None]
        )
        k_positions = (
            jax.lax.broadcasted_iota(jnp.int32, qk, 3)
            + (-1 * cache_starts)[:, None, None, None]
        ) % cache_size
        causal_mask = q_positions >= k_positions
        combined_mask = jnp.logical_and(segment_mask, causal_mask)
        return combined_mask
    else:
        return segment_mask


def repeat_kv(hidden_states: jax.Array, n_rep: int) -> jax.Array:
    """
    Equivalent to torch.repeat_interleave(x, dim=1, repeats=n_rep).
    Expands hidden states from (batch, num_kv_heads, slen, head_dim)
    to (batch, num_attention_heads, slen, head_dim).

    Matches PyTorch's repeat_kv for exact numerical behavior.
    """
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    # [b, kh, T, d] -> [b, kh, 1, T, d] -> [b, kh, n_rep, T, d]
    hidden_states = jnp.expand_dims(hidden_states, axis=2)
    hidden_states = jnp.tile(hidden_states, (1, 1, n_rep, 1, 1))
    # [b, kh, n_rep, T, d] -> [b, kh*n_rep, T, d]
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


@partial(auto_axes, out_sharding=P(BATCH_AXIS_NAME))
def attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    q_offset: jax.Array,
    cache_starts: jax.Array | None,
    cfg: Config,
) -> jax.Array:
    """
    Compute attention.

    Args:
    q: Query tensor of shape (batch_size, num_heads, q_len, head_dim)
    k: Key tensor of shape (batch_size, num_kv_heads, k_len, head_dim)
    v: Value tensor of shape (batch_size, num_kv_heads, k_len, head_dim)
    q_segment_ids: Query segment IDs of shape (batch_size, q_len)
    kv_segment_ids: Key segment IDs of shape (batch_size, k_len)
    q_offset: Query offset of shape (batch_size,)
    cfg: Configuration object

    Returns:
    Attention output of shape (batch_size, num_heads, q_len, head_dim)
    """

    scale = cfg.head_dim**-0.5

    # Grouped-query attention: repeat K/V heads to match Q heads
    # This matches PyTorch's repeat_kv implementation exactly
    b, qh, t, d = q.shape
    _, kh, T, _ = k.shape
    num_key_value_groups = qh // kh

    # Expand K and V to match number of Q heads
    k_expanded = repeat_kv(k, num_key_value_groups)  # [b, qh, T, d]
    v_expanded = repeat_kv(v, num_key_value_groups)  # [b, qh, T, d]

    # Standard attention computation (matches PyTorch eager_attention_forward)
    # Q @ K^T with scaling
    qk = (
        jnp.einsum(
            "bhtd,bhTd->bhtT", q, k_expanded, precision=jax.lax.Precision.HIGHEST
        )
        * scale
    )

    mask = make_attention_mask(
        t, T, q_segment_ids, kv_segment_ids, q_offset, cfg.causal, cache_starts
    )
    # Apply the combined mask
    qk = jnp.where(mask, qk, -1e30)

    # Softmax in float32, cast back to input dtype (matches PyTorch)
    attn = jax.nn.softmax(qk.astype(jnp.float32), axis=-1).astype(cfg.dtype)

    # Attention @ V
    output = jnp.einsum(
        "bhtT,bhTd->bhtd", attn, v_expanded, precision=jax.lax.Precision.HIGHEST
    ).astype(cfg.dtype)
    return output


def attention_kernel(
    q, k, v, q_segment_ids, kv_segment_ids, q_offset, starts, lengths, cfg: Config
):
    """Flash attention kernel"""

    # handle grouped query attention
    assert q.shape[-3] % k.shape[-3] == 0
    scale = q.shape[-1] ** -0.5

    l2p = lambda *logical: logical_to_physical(logical, cfg.rules)

    kv_repeats = q.shape[-3] // k.shape[-3]
    q_spec = P(
        *(
            l2p("batch", "kv_heads")
            + tuple(set(*l2p("q_heads")) - set(*l2p("kv_heads")))
            + l2p("sequence", "head_dim")
        )
    )
    q_shape__ = q.shape
    q = jax.lax.reshape(
        q,
        (q.shape[:-3] + (k.shape[-3], kv_repeats, q.shape[-2], q.shape[-1])),
        out_sharding=q_spec,
    )

    # shard_map - only shard over batch axis, not tensor axes
    in_specs = (
        P(l2p("batch")[0], None, None, None, None),  # q: only shard batch
        P(l2p("batch")[0], None, None, None),  # k: only shard batch
        P(l2p("batch")[0], None, None, None),  # v: only shard batch
        P(l2p("batch")[0], None),  # q_segment_ids: only shard batch
        P(l2p("batch")[0], None),  # kv_segment_ids: only shard batch
        P(l2p("batch")[0]),  # starts: only shard batch
        P(l2p("batch")[0]),  # lengths: only shard batch
    )
    out_specs = P(l2p("batch")[0], None, None, None, None)

    @partial(
        shard_map,
        mesh=cfg.mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_rep=False,
    )
    def _f(q, k, v, q_segment_ids, kv_segment_ids, starts, lengths):
        q_org_shape = q.shape

        # Splash attention works for both prefill and decode
        mask = mask_lib.MultiHeadMask(
            [
                mask_lib.CausalMask((q.shape[-2], k.shape[-2]))
                for _ in range(q.shape[-3])
            ]
        )
        block_q, block_kv = min(q.shape[-2], 512), min(k.shape[-2], 1024)
        block_sizes = splash.BlockSizes(
            block_q=block_q, block_kv=block_kv, block_kv_compute=block_kv
        )
        attn_fn = splash.make_splash_mqa_single_device(
            mask=mask, block_sizes=block_sizes
        )
        attn_fn = jax.vmap(
            jax.vmap(attn_fn, in_axes=(0, 0, 0, None)), in_axes=(0, 0, 0, 0)
        )

        segment_ids = splash.SegmentIds(q=q_segment_ids, kv=kv_segment_ids)
        ret = attn_fn(q * scale, k, v, segment_ids)

        return ret.reshape(q_org_shape)

    lengths = jnp.broadcast_to(lengths, starts.shape)
    ret = _f(q, k, v, q_segment_ids, kv_segment_ids, starts, lengths).astype(
        jnp.bfloat16
    )
    return jax.lax.reshape(
        ret, q_shape__, out_sharding=l2p("batch", "q_heads", "sequence", "head_dim")
    )


def attention_block(
    x: jax.Array,
    segment_ids: jax.Array,
    layer: Layer,
    sin: jax.Array,
    cos: jax.Array,
    cfg: Config,
    cache: KVCache | None = None,
    idx: int | None = None,
):
    l2p = lambda *specs: logical_to_physical(specs, cfg.rules)
    x = x.astype(cfg.dtype)

    # Multi-head attention
    with jax.named_scope("qkv_matmul"):
        q = (
            jnp.einsum(
                "btd,dhq->bhtq", x, layer.q, precision=jax.lax.Precision.HIGHEST
            ).astype(cfg.dtype)
            + layer.q_bias[None, :, None, :]
        )
        k = (
            jnp.einsum(
                "btd,dhq->bhtq", x, layer.k, precision=jax.lax.Precision.HIGHEST
            ).astype(cfg.dtype)
            + layer.k_bias[None, :, None, :]
        )
        v = (
            jnp.einsum(
                "btd,dhq->bhtq", x, layer.v, precision=jax.lax.Precision.HIGHEST
            ).astype(cfg.dtype)
            + layer.v_bias[None, :, None, :]
        )

    # Apply rotary embeddings
    with jax.named_scope("rope"):
        q, k = apply_rotary_embedding(q, sin, cos), apply_rotary_embedding(k, sin, cos)

    with jax.named_scope("cache_update"):
        starts = None
        if is_type(cache, KVCache):
            it = jnp.maximum(cache.iter, 0)
            k = update_slice(cache.k[idx], k, it, update_axis=cache.time_axis)
            v = update_slice(cache.v[idx], v, it, update_axis=cache.time_axis)
            time_indices = (
                jnp.arange(0, v.shape[cache.time_axis])[None, :] - cache.starts[:, None]
            ) % cache.size  # [B, T]

            q_segment_ids = jnp.where(segment_ids != 0, 1, 0)
            incremental_position = jnp.max(_length_minus_right_padding(segment_ids))
            # i.e. valid below where we've written things [B, T]
            kv_segment_ids = (time_indices >= 0) & (
                time_indices < cache.fill_len()[:, None] + incremental_position
            )
            q_offset = cache.fill_len() - _count_left_padding(
                segment_ids, 0
            )  # 0 is the pad "token" for segment_ids
            starts, lengths = cache.starts, cache.fill_len()
            cache_updates = (k, v)
        else:
            # this supports prefill only; no support for a ring cache buffer here
            q_segment_ids, kv_segment_ids = segment_ids, segment_ids
            q_offset = jnp.zeros(x.shape[0], dtype=jnp.int32)
            starts, lengths = (
                _count_left_padding(segment_ids, 0),
                _length_minus_right_padding(kv_segment_ids),
            )
            cache_updates = (k, v)

    # Compute attention
    with jax.named_scope("attention"):
        if cfg.use_prefill_attn_kernel:
            # Use flash attention kernel for both prefill and decode (when enabled)
            attn_out = attention_kernel(
                q,
                k,
                v,
                q_segment_ids,
                kv_segment_ids,
                q_offset,
                starts=starts,
                lengths=lengths,
                cfg=cfg,
            )
        else:
            # Use regular attention
            attn_out = attention(
                q, k, v, q_segment_ids, kv_segment_ids, q_offset, starts, cfg
            )

    # Project attention output
    with jax.named_scope("projection"):
        attn_out = jnp.einsum(
            "bhtq,hqd->btd",
            attn_out,
            layer.o,
            precision=jax.lax.Precision.HIGHEST,
            out_sharding=l2p("batch", "sequence", "act_embed"),
        ).astype(cfg.dtype)
    return attn_out, cache_updates


def ffn_block(x: jax.Array, layer: Layer, cfg: Config):
    l2p = lambda *specs: logical_to_physical(specs, cfg.rules)
    dtype = cfg.dtype
    with jax.named_scope("gate"):
        ff_gate = jax.nn.silu(
            jnp.einsum(
                "btd,df->btf", x, layer.w_gate, precision=jax.lax.Precision.HIGHEST
            )
        ).astype(dtype)
    with jax.named_scope("up_proj"):
        ff_up = jnp.einsum(
            "btd,df->btf", x, layer.w_up, precision=jax.lax.Precision.HIGHEST
        ).astype(dtype)
    with jax.named_scope("down_proj"):
        ff_out = jnp.einsum(
            "btf,fd->btd",
            ff_gate * ff_up,
            layer.w_down,
            precision=jax.lax.Precision.HIGHEST,
            out_sharding=l2p("batch", "sequence", "act_embed"),
        ).astype(dtype)
    return ff_out


def forward_layer(
    x: jax.Array,
    segment_ids: jax.Array,
    layer: Layer,
    sin: jax.Array,
    cos: jax.Array,
    idx: int,
    cfg: Config,
    cache: KVCache | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    x = x.astype(cfg.dtype)

    # Attention block
    with jax.named_scope("attn_pre_norm"):
        attn_in = rms_norm(x, layer.attn_pre_gamma)
    attn_out, cache_updates = attention_block(
        attn_in, segment_ids, layer, sin, cos, cfg, cache, idx
    )
    with jax.named_scope("residual"):
        x = x + attn_out.astype(cfg.dtype)

    # FFN block
    with jax.named_scope("attn_post_norm"):
        ff_in = rms_norm(x, layer.attn_post_gamma)
    with jax.named_scope("ffn"):
        ff_out = ffn_block(ff_in, layer, cfg)
    with jax.named_scope("residual"):
        x = x + ff_out.astype(cfg.dtype)

    return x, cache_updates


def forward(
    x: jax.Array,
    segment_ids: jax.Array,
    weights: Weights,
    cfg: Config,
    cache: KVCache | None = None,
):
    l2p = lambda *args: logical_to_physical(args, cfg.rules)
    # Embed input tokens [B, T] -> [B, T D]
    x = weights.embedding.at[x, :].get(
        out_sharding=l2p("batch", "sequence", "act_embed")
    )
    positions = segment_ids_to_positions(segment_ids)  # already shifted by padding
    # Apply rotary embeddings: [B, T, head_dim]
    if cache is not None:
        # For inference with cache, we need to index the positional embeddings
        positions = cache.fill_len()[:, None] + positions
    # NOTE: At inference time this only works for UNPACKED sequences.
    sin, cos = _generate_pos_embeddings(
        positions, cfg.head_dim, cfg
    )  # [B, T, head_dim]
    sin, cos = sin.astype(cfg.dtype), cos.astype(cfg.dtype)

    all_cache_updates = []
    for idx, layer in enumerate(weights.layers):
        x, cache_updates = forward_layer(
            x, segment_ids, layer, sin, cos, idx, cfg, cache
        )
        all_cache_updates.append(cache_updates)

    x = rms_norm(x, weights.gamma_final)  # Final layer norm.
    logits = jnp.einsum(
        "btd,dv->btv", x, weights.lm_head, precision=jax.lax.Precision.HIGHEST
    )  # Project to vocabulary size

    if is_type(cache, KVCache):
        cache.k, cache.v = (
            [z[0] for z in all_cache_updates],
            [z[1] for z in all_cache_updates],
        )
        new_iter = (
            jnp.maximum(0, cache.iter)
            + jnp.max(_length_minus_right_padding(segment_ids))
        ) % cache.size
        cache = dataclasses.replace(cache, iter=new_iter)
        return logits, cache
    else:
        return logits, all_cache_updates


# serialization
def save_pytree(weights, path):
    flat_data = odict(
        ("weights" + "".join(map(str, k)), v)
        for k, v in jax.tree.flatten_with_path(weights)[0]
    )
    ser.save(flat_data, path)  # save a flatten with path to avoid custom


def load_pytree(path, sharding=None):
    flat_sharding = odict(
        ("weights" + "".join(map(str, k)), v)
        for k, v in jax.tree.flatten_with_path(sharding)[0]
    )
    data = jax.tree.unflatten(
        jax.tree.structure(sharding), jax.tree.leaves(ser.load(path, flat_sharding))
    )
    return data


# Inference.
@partial(jax.jit, static_argnums=(1, 2))
def prepare_chunk(chunk, pad_to: int, pad_id: int):
    # [bs, length] -> [bs, padded]
    if chunk.ndim == 1:
        chunk = chunk[None, :]
    chunk = jnp.pad(chunk, [(0, 0), (0, pad_to - chunk.shape[-1])])
    segment_ids = jnp.where(chunk != pad_id, 1, 0).astype(jnp.int32)
    return chunk, segment_ids


def prefill(
    tokens: jax.Array,
    weights: Weights,
    cache: KVCache | None,
    cfg: Config,
    pad_id: int = 0,
):
    """Samples from a prompt."""
    # Calculate the next power of 2 for padding, up to cfg.max_seq.
    pad_to = 2 ** math.ceil(math.log2((tokens.shape[-1])))

    prompt, prompt_segment_ids = prepare_chunk(tokens, pad_to=pad_to, pad_id=pad_id)
    assert prompt.ndim == 2

    logits_shardings = jax.sharding.NamedSharding(
        cfg.mesh, P(BATCH_AXIS_NAME, None, None)
    )
    cache_shardings = KVCache.shardings(
        cfg, cache.batch_size if cache is not None else tokens.shape[0]
    )

    if is_type(cache, KVCache):
        cache = dataclasses.replace(
            cache,
            iter=-jnp.ones_like(cache.iter),
            starts=_count_left_padding(tokens, pad_id=pad_id),
        )
        logits, cache = jax.jit(
            forward,
            donate_argnums=(4,),
            out_shardings=(logits_shardings, cache_shardings),
        )(prompt, prompt_segment_ids, weights, cfg, cache)
    else:
        cache_shardings = KVCache.shardings(dataclasses.replace(cfg), tokens.shape[0])
        kv_sharding = [
            (cache_shardings.k[idx], cache_shardings.v[idx])
            for idx in range(cfg.num_layers)
        ]
        logits, kv_list = jax.jit(
            forward, out_shardings=(logits_shardings, kv_sharding)
        )(prompt, prompt_segment_ids, weights, cfg, None)
        cache = kv_list
    next_tokens = jax.jit(jnp.argmax, static_argnames=("axis",))(logits, axis=-1)
    return next_tokens, logits, cache


prefill.forward = forward


@partial(jax.jit, donate_argnames=("cache",))
def decode_step(last_tokens: jax.Array, weights: Weights, cache: KVCache, cfg: Config):
    segment_ids = jnp.ones(last_tokens.shape, dtype=jnp.int32)
    next_logits, cache = forward(last_tokens, segment_ids, weights, cfg, cache)
    next_tokens = jnp.argmax(next_logits, -1)
    next_tokens = reshard(next_tokens, P())
    return next_tokens, cache
