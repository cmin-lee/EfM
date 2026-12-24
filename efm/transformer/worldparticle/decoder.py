# Copied verbatim from WorldParticle models/super_particle_layers.py (SuperParticleDecoderLayer, SuperParticleDecoder).
import torch
import torch.nn as nn
from .attention import MultiHeadAttention, FeedForwardGeLU, FeedForwardSwiGLU
from .rms_norm import RMSNorm

class SuperParticleDecoderLayer(nn.Module):
    """
    A single decoder layer that performs:
    1. Cross-attention from query particles to super-particles
    2. Self-attention among query particles
    3. Feed-forward network

    This follows a standard transformer decoder architecture with pre-normalization.
    """

    def __init__(
        self,
        query_particle_feat_dim: int,
        super_particle_feat_dim: int,
        num_heads: int = 8,
        ffn_hidden_dim: int = 256,
        dropout: float = 0.1,
        bias: bool = True,
        activation: str = 'swiglu',
        norm_type: str = 'rms_norm',
        qk_norm: bool = True,
        enable_self_attn: bool = True,
        enable_ffn: bool = True,
    ):
        """
        Args:
            query_particle_feat_dim: Feature dimension of query particles
            super_particle_feat_dim: Feature dimension of super-particles (keys/values)
            num_heads: Number of attention heads
            ffn_hidden_dim: Hidden dimension for feed-forward network
            dropout: Dropout rate
            bias: Whether to use bias in linear layers
            activation: FFN activation function ('swiglu' or 'gelu')
            norm_type: Normalization type ('layer_norm' or 'rms_norm')
            qk_norm: Whether to apply QK normalization in attention
            enable_self_attn: Whether to keep self-attention in this layer
            enable_ffn: Whether to keep FFN in this layer
        """
        super().__init__()

        self.query_particle_feat_dim = query_particle_feat_dim
        self.super_particle_feat_dim = super_particle_feat_dim
        self.num_heads = num_heads
        self.head_dim = query_particle_feat_dim // num_heads
        self.enable_self_attn = bool(enable_self_attn)
        self.enable_ffn = bool(enable_ffn)

        assert query_particle_feat_dim % num_heads == 0, \
            f"query_particle_feat_dim {query_particle_feat_dim} must be divisible by num_heads {num_heads}"

        # Choose normalization module
        if norm_type == 'layer_norm':
            norm_module = nn.LayerNorm
        elif norm_type == 'rms_norm':
            norm_module = RMSNorm
        else:
            raise ValueError(f"Unsupported norm_type: {norm_type}")

        # Dropout for residual connections
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # ============= Cross-Attention Components =============
        # Pre-norm for cross-attention
        self.query_norm = norm_module(query_particle_feat_dim, eps=1e-6)
        self.cross_kv_norm = norm_module(super_particle_feat_dim, eps=1e-6)

        # Multi-head cross-attention: query particles attend to super-particles
        self.multihead_cross_attn = MultiHeadAttention(
            query_dim=query_particle_feat_dim,
            num_heads=num_heads,
            kv_dim=super_particle_feat_dim,
            bias=bias,
            qk_norm=qk_norm,
            norm_type=norm_type
        )

        # ============= Self-Attention Components =============
        if self.enable_self_attn:
            # Pre-norm for self-attention
            self.self_attn_norm = norm_module(query_particle_feat_dim, eps=1e-6)

            # Multi-head self-attention among query particles
            self.self_attn = MultiHeadAttention(
                query_dim=query_particle_feat_dim,
                num_heads=num_heads,
                kv_dim=None,  # Self-attention
                bias=bias,
                qk_norm=qk_norm,
                norm_type=norm_type
            )
        else:
            self.self_attn_norm = None
            self.self_attn = None

        # ============= Feed-Forward Network =============
        if self.enable_ffn:
            # Pre-norm for FFN
            self.ffn_norm = norm_module(query_particle_feat_dim, eps=1e-6)

            # Choose FFN activation type
            if activation == 'swiglu':
                self.ffn = FeedForwardSwiGLU(
                    dim=query_particle_feat_dim,
                    hidden_dim=ffn_hidden_dim,
                    dropout=dropout,
                    bias=bias
                )
            elif activation == 'gelu':
                self.ffn = FeedForwardGeLU(
                    dim=query_particle_feat_dim,
                    hidden_dim=ffn_hidden_dim,
                    dropout=dropout,
                    bias=bias
                )
            else:
                raise ValueError(f"Unsupported activation: {activation}")
        else:
            self.ffn_norm = None
            self.ffn = None

    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        rope_cos: torch.Tensor = None,
        rope_sin: torch.Tensor = None,
        rope_ctx_cos: torch.Tensor = None,
        rope_ctx_sin: torch.Tensor = None,
    ):
        """
        Forward pass of the decoder layer.

        Args:
            query: Query particle features [B, N_query, query_dim]
            kv: Super-particle features (keys/values) [B, N_super, super_dim]
            rope_cos: Cosine RoPE embeddings for queries
            rope_sin: Sine RoPE embeddings for queries
            rope_ctx_cos: Cosine RoPE embeddings for keys/values
            rope_ctx_sin: Sine RoPE embeddings for keys/values

        Returns:
            Updated query particle features [B, N_query, query_dim]
        """
        # ============= Cross-Attention Block =============
        # Query particles attend to super-particles
        residual = query
        q = self.query_norm(query)
        kv_normed = self.cross_kv_norm(kv)

        cross_attn_output = self.multihead_cross_attn(
            q=q,
            k=kv_normed,
            v=kv_normed,
            src_key_padding_mask=None,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            rope_ctx_cos=rope_ctx_cos,
            rope_ctx_sin=rope_ctx_sin
        )

        query = residual + self.dropout(cross_attn_output)

        # ============= Self-Attention Block =============
        # Query particles attend to each other
        if self.enable_self_attn:
            residual = query
            q = self.self_attn_norm(query)

            self_attn_output = self.self_attn(
                q=q,
                k=q,
                v=q,
                src_key_padding_mask=None,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                rope_ctx_cos=None,
                rope_ctx_sin=None
            )
            query = residual + self.dropout(self_attn_output)

        # ============= Feed-Forward Block =============
        if self.enable_ffn:
            residual = query
            ffn_output = self.ffn(self.ffn_norm(query))
            query = residual + self.dropout(ffn_output)

        return query

class SuperParticleDecoder(nn.Module):
    """
    Super-Particle Decoder that stacks self-attention, cross-attention, and FFN layers.

    This decoder processes super-particles (from slot attention) by:
    1. Self-attention among super-particles (with optional RoPE)
    2. Cross-attention from super-particles to all particles (with RoPE)
    3. Feed-forward network

    All with residual connections and layer normalization.

    Architecture inspired by standard transformer decoder blocks.

    """

    def __init__(
        self,
        num_layers: int,
        query_particle_feat_dim: int,
        super_particle_feat_dim: int,
        num_heads: int = 8,
        ffn_hidden_dim: int = 256,
        dropout: float = 0.1,
        bias: bool = True,
        activation: str = 'swiglu',
        norm_type: str = 'rms_norm',
        qk_norm: bool = True,
        enable_self_attn: bool = True,
        enable_ffn: bool = True,
    ):
        """
        Args:
            dim: Model dimension (must match input feature dim)
            num_heads: Number of attention heads
            ffn_hidden_dim: Hidden dimension for FFN
            dropout: Dropout rate
            bias: Whether to use bias in linear layers
            activation: FFN activation ('swiglu' or 'gelu')
            norm_type: Normalization type ('layer_norm' or 'rms_norm')
            qk_norm: Whether to apply QK normalization in attention
            enable_self_attn: Whether to keep self-attention in each decoder layer
            enable_ffn: Whether to keep FFN in each decoder layer
            use_rope_self_attn: Whether to use RoPE in self-attention
            use_rope_cross_attn: Whether to use RoPE in cross-attention
            rope_dim: Dimension for RoPE encoding (auto-computed if None)
        """
        super().__init__()

        self.query_particle_feat_dim = query_particle_feat_dim
        self.super_particle_feat_dim = super_particle_feat_dim
        self.num_heads = num_heads
        self.head_dim = query_particle_feat_dim // num_heads
        assert query_particle_feat_dim % num_heads == 0, f"query_particle_feat_dim {query_particle_feat_dim} must be divisible by num_heads {num_heads}"

        # layers
        self.layers = nn.ModuleList([
            SuperParticleDecoderLayer(
                query_particle_feat_dim=query_particle_feat_dim,
                super_particle_feat_dim=super_particle_feat_dim,
                num_heads=num_heads,
                ffn_hidden_dim=ffn_hidden_dim,
                dropout=dropout,
                bias=bias,
                activation=activation,
                norm_type=norm_type,
                qk_norm=qk_norm,
                enable_self_attn=enable_self_attn,
                enable_ffn=enable_ffn,
            ) for _ in range(num_layers)
        ])
                

    def forward(
        self,
        super_particles_feat: torch.Tensor,
        particles_feat: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        rope_ctx_cos: torch.Tensor,
        rope_ctx_sin: torch.Tensor,
    ):
        for idx, layer in enumerate(self.layers):
            particles_feat = layer(
                query=particles_feat,
                kv=super_particles_feat,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                rope_ctx_cos=rope_ctx_cos,
                rope_ctx_sin=rope_ctx_sin,
            )
        return particles_feat
