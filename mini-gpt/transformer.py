"""教学版 Mini Transformer。

这里实现的是一个极度简化的 GPT 风格网络，只保留最关键的路径：
token embedding -> position embedding -> 多层 Transformer block -> 词表 logits。
它的目标不是追求性能，而是让学习者能从源码里看清楚数据如何流动。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniTransformer(nn.Module):
    """最外层语言模型，负责把 token 序列映射成每个位置的下一个 token 概率。"""

    def __init__(self, vocab_size=100, d_model=64, n_heads=4, n_layers=2, max_seq_len=512):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # token_embedding 负责“这个字符是什么”，
        # pos_embedding 负责“这个字符出现在第几个位置”。
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        # 多层 block 串联，层数越多，模型提取上下文关系的能力通常越强。
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])

        # 最后把隐藏状态投影回词表维度，得到 logits。
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """前向传播。

        输入:
        - x: shape 为 (batch_size, seq_len) 的 token ID 张量

        输出:
        - logits: shape 为 (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = x.shape

        # token_emb 的形状会从 (B, T) 变成 (B, T, d_model)。
        token_emb = self.token_embedding(x)

        # 位置索引只和序列长度有关，不和 batch 大小有关。
        pos = torch.arange(seq_len, device=x.device)
        pos_emb = self.pos_embedding(pos)

        # 利用广播机制，把 (T, d_model) 的位置向量加到每个 batch 上。
        x = token_emb + pos_emb

        # 经过多个 block 后，每个位置都会融合上下文信息。
        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)

        return logits


class TransformerBlock(nn.Module):
    """标准残差块：自注意力 + 前馈网络。"""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Pre-LN 写法：先做 LayerNorm，再进入子层，再加残差。
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class MultiHeadAttention(nn.Module):
    """手写多头自注意力，帮助新手看清 Q/K/V 的计算过程。"""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        # 每个 head 只处理总特征维度的一部分。
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape

        # 把同一个输入映射成 Query、Key、Value 三组表示。
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 先拆出 head 维度，再把张量变成 (B, heads, T, head_dim)。
        # 这样每个 head 都可以独立计算注意力。
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Q @ K^T 得到任意两个位置之间的相关性分数。
        # 再除以 sqrt(head_dim) 做缩放，避免数值过大。
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)

        # 把多个 head 的结果重新拼回 (B, T, d_model)。
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )

        output = self.out_proj(attn_output)
        return output


class FeedForward(nn.Module):
    """位置前馈网络，对每个时间步独立做非线性映射。"""

    def __init__(self, d_model, d_ff=None):
        super().__init__()
        if d_ff is None:
            # Transformer 中常见做法是中间层放大到 4 倍。
            d_ff = 4 * d_model

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))


if __name__ == "__main__":
    # 这个自测代码只是验证形状能否跑通。
    model = MiniTransformer()
    input_ids = torch.randint(0, 100, (1, 10))
    output = model(input_ids)
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {output.shape}")

    input_ids_batch = torch.randint(0, 100, (2, 15))
    output_batch = model(input_ids_batch)
    print(f"Batch input shape: {input_ids_batch.shape}")
    print(f"Batch output shape: {output_batch.shape}")
