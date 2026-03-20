"""Mini Transformer 脚手架。

这个文件不是最终实现，而是给学习者保留 TODO 的半成品版本。
它的价值在于让你只关注核心空白位置，不需要从零写完整结构。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniTransformer(nn.Module):
    def __init__(self, vocab_size=100, d_model=64, n_heads=4, n_layers=2, max_len=512):
        super().__init__()
        self.d_model = d_model

        # TODO: 实现这些层。它们共同组成最小可运行的 GPT 样式网络。
        # self.token_embedding = nn.Embedding(???, ???)
        # self.position_embedding = nn.Embedding(???, ???)
        # self.layers = nn.ModuleList([??? for _ in range(n_layers)])
        # self.ln_final = nn.LayerNorm(???)
        # self.lm_head = nn.Linear(???, ???)

        # 提示：
        # - token_embedding: vocab_size -> d_model
        # - position_embedding: max_len -> d_model
        # - each layer contains attention and feed forward
        # - lm_head: d_model -> vocab_size

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape

        # TODO: 实现前向传播。
        # 1. Get token embeddings
        # 2. Add position embeddings
        # 3. Pass through all transformer layers
        # 4. Apply final layer norm
        # 5. Pass through lm_head to get logits

        # x = self.token_embedding(input_ids)
        # positions = torch.arange(seq_len, device=input_ids.device)
        # x = x + self.position_embedding(positions)
        # ...

        pass  # Remove this line and implement the logic above


class TransformerBlock(nn.Module):
    """一个标准 Transformer block：注意力 + 前馈网络。"""

    def __init__(self, d_model, n_heads):
        super().__init__()
        # TODO: 实现这里的组件。
        # self.attention = nn.MultiheadAttention(???, ???)
        # self.ln1 = nn.LayerNorm(???)
        # self.ffn = FeedForward(???)
        # self.ln2 = nn.LayerNorm(???)
        pass

    def forward(self, x):
        # TODO: 实现残差连接与层归一化的顺序。
        # x = x + self.attention(...)
        # x = self.ln1(x)
        # x = x + self.ffn(x)
        # x = self.ln2(x)
        pass


class FeedForward(nn.Module):
    """前馈网络：两层全连接，中间接激活函数。"""

    def __init__(self, d_model, d_ff=None):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        # TODO: 实现两层 MLP。
        # self.fc1 = nn.Linear(???, ???)
        # self.fc2 = nn.Linear(???, ???)
        pass

    def forward(self, x):
        # TODO: 按照 fc1 -> relu -> fc2 的顺序实现。
        pass


# 测试代码用于帮助学习者快速验证自己是否把 TODO 补齐了。
if __name__ == "__main__":
    model = MiniTransformer(vocab_size=100, d_model=64, n_heads=4, n_layers=2)

    batch_size = 2
    seq_len = 10
    input_ids = torch.randint(0, 100, (batch_size, seq_len))

    try:
        output = model(input_ids)
        print("鉁?Forward pass successful!")
        print(f"Input shape: {input_ids.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Expected: ({batch_size}, {seq_len}, 100)")

        if output.shape == (batch_size, seq_len, 100):
            print("鉁?Shape correct!")
        else:
            print("鉂?Shape incorrect, check your implementation")
    except Exception as e:
        print(f"鉂?Error occurred: {e}")
        print("Hint: Check if all TODOs are implemented")
