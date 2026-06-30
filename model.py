import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class PatchTokenizer(nn.Module):
    """
    把每个 channel-time patch 映射成 Transformer token embedding。

    输入:
        [B, S, L]

    输出:
        [B, S, d_model]
    """
    def __init__(self, input_dim: int, d_model: int, dropout: float = 0.1):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.proj(x)


class FlashSelfAttention(nn.Module):
    """
    多头自注意力, 通过 F.scaled_dot_product_attention 调用 PyTorch 内置的
    FlashAttention-2 / memory-efficient 融合 kernel。

    在 bf16/fp16 且 head_dim<=256 时, SDPA 会自动选择融合 kernel:
      - 无 mask     -> FlashAttention-2 后端 (最快)
      - 有 key mask -> memory-efficient 后端 (同样 O(S) 显存, 略慢)
    encoder 是双向的 (is_causal=False)。
    """
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_dropout = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, attn_mask=None):
        B, S, D = x.shape

        qkv = self.qkv(x)                                    # [B, S, 3D]
        qkv = qkv.view(B, S, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                     # [3, B, H, S, hd]
        q, k, v = qkv[0], qkv[1], qkv[2]                     # each [B, H, S, hd]

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,   # [B,1,1,S] bool: True=可被 attend 的有效 key
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=False,
        )                                                    # [B, H, S, hd]

        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """
    Pre-norm Transformer block (等价于 nn.TransformerEncoderLayer 的
    norm_first=True + gelu), 注意力部分换成 FlashSelfAttention。
    """
    def __init__(self, d_model, n_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        hidden = int(d_model * mlp_ratio)

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = FlashSelfAttention(d_model, n_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        x = x + self.dropout(self.attn(self.norm1(x), attn_mask=attn_mask))
        h = self.fc2(self.dropout(self.act(self.fc1(self.norm2(x)))))
        x = x + self.dropout(h)
        return x


class EEGTransformerEncoder(nn.Module):
    """
    Transformer Encoder (FlashAttention via SDPA + 可选梯度检查点)
    """
    def __init__(
        self,
        d_model=2048,
        n_heads=16,
        depth=24,
        mlp_ratio=4.0,
        dropout=0.1,
        use_grad_checkpoint=False,
    ):
        super().__init__()

        self.use_grad_checkpoint = use_grad_checkpoint

        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

    def forward(self, x, attn_mask=None):
        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                x = checkpoint(layer, x, attn_mask, use_reentrant=False)
            else:
                x = layer(x, attn_mask=attn_mask)
        return x


class TimeFreqTokenHead(nn.Module):
    """
    对每个 channel-time token 输出频段能量时间轨迹。

    输入:
        [B, S, d_model]

    输出:
        [B, S, F, K]
    """
    def __init__(
        self,
        d_model: int,
        n_bands: int,
        frames_per_patch: int,
    ):
        super().__init__()

        self.n_bands = n_bands
        self.frames_per_patch = frames_per_patch

        output_dim = n_bands * frames_per_patch

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, output_dim),
        )

    def forward(self, x):
        out = self.head(x)

        B, S, _ = out.shape

        out = out.view(
            B,
            S,
            self.n_bands,
            self.frames_per_patch,
        )

        return out


class EEGPretrainModel(nn.Module):
    """
    ViT-style EEG 预训练模型。

    一个 token = 一个通道上的一个时间 patch。

    输入:
        token_inputs: [B, S, L]
        token_channel_indices: [B, S]
        token_time_indices: [B, S]

    输出:
        pred: [B, S, F, K]
    """
    def __init__(
        self,
        input_dim,
        d_model,
        n_heads,
        depth,
        mlp_ratio,
        dropout,
        n_channels,
        n_time_patches,
        n_bands,
        frames_per_patch,
        use_grad_checkpoint=False,
    ):
        super().__init__()

        self.n_channels = n_channels
        self.n_time_patches = n_time_patches

        self.tokenizer = PatchTokenizer(
            input_dim=input_dim,
            d_model=d_model,
            dropout=dropout,
        )

        self.channel_embed = nn.Embedding(
            num_embeddings=n_channels,
            embedding_dim=d_model,
        )

        self.time_embed = nn.Embedding(
            num_embeddings=n_time_patches,
            embedding_dim=d_model,
        )

        self.encoder = EEGTransformerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            depth=depth,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            use_grad_checkpoint=use_grad_checkpoint,
        )

        self.head = TimeFreqTokenHead(
            d_model=d_model,
            n_bands=n_bands,
            frames_per_patch=frames_per_patch,
        )
        self.depth = depth
        self.apply(self._init_weights)

        # Scale residual projections by 1/sqrt(2*depth) for deep stability.
        scale = (2 * depth) ** -0.5
        for name, p in self.named_parameters():
            # attn output proj (out_proj) + FFN second linear (fc2) 是写残差的层
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                with torch.no_grad():
                    p.mul_(scale)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        token_inputs,
        token_channel_indices,
        token_time_indices,
        token_valid_mask=None,
    ):
        """
        Args:
            token_inputs: [B, S, L]
            token_channel_indices: [B, S]
            token_time_indices: [B, S]
            token_valid_mask: [B, S]  (1=有效, 0=无效/padding); 传入则做 key padding

        Returns:
            pred: [B, S, F, K]
        """
        x = self.tokenizer(token_inputs)

        ch_pos = self.channel_embed(token_channel_indices)
        time_pos = self.time_embed(token_time_indices)

        x = x + ch_pos + time_pos

        # 无效 token 不应被 attend: 构造 key padding mask [B,1,1,S], True=有效 key
        attn_mask = None
        if token_valid_mask is not None:
            attn_mask = token_valid_mask.bool()[:, None, None, :]

        x = self.encoder(x, attn_mask=attn_mask)

        pred = self.head(x)

        return pred
