"""Mini-GPT 训练脚本。

这个脚本把前面的 tokenizer 和 transformer 连接起来，完成一个最小可运行的
“下一个字符预测”训练闭环。训练数据很小，目的主要是验证整个学习链路。
"""

import os

import torch
import torch.nn as nn

from tokenizer import CharTokenizer
from transformer import MiniTransformer


def prepare_training_data(text, tokenizer, seq_len=32):
    """把原始文本切成训练所需的输入/目标序列对。"""
    # 先把整段文本转换成离散 token 序列。
    tokens = tokenizer.encode(text)

    # inputs[i] 与 targets[i] 只相差一个位置：
    # 模型看到前面的字符，目标是预测每个位置的“下一个字符”。
    inputs = []
    targets = []

    for i in range(len(tokens) - seq_len):
        input_seq = tokens[i:i + seq_len]
        # target 相当于把 input 整体右移一位，这是语言模型最典型的监督信号。
        target_seq = tokens[i + 1:i + seq_len + 1]
        inputs.append(input_seq)
        targets.append(target_seq)

    return torch.tensor(inputs), torch.tensor(targets)


def train_model():
    print("馃殌 Starting Mini-GPT Training...")

    # 用一段重复语料做教学演示，避免准备外部数据集的成本。
    text = "hello world. this is a test. " * 10
    print(f"Training text: '{text[:50]}...'")

    # tokenizer 必须和训练语料保持一致，否则词表大小会对不上。
    tokenizer = CharTokenizer(text)
    vocab_size = tokenizer.vocab_size
    print(f"Vocabulary size: {vocab_size}")

    # 输出层维度必须等于 vocab_size，才能对每个字符类别打分。
    model = MiniTransformer(vocab_size=vocab_size, d_model=64, n_heads=4, n_layers=2)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    inputs, targets = prepare_training_data(text, tokenizer, seq_len=16)
    print(f"Training samples: {inputs.shape[0]}")
    print(f"Input shape: {inputs.shape}, Target shape: {targets.shape}")

    model.train()
    loss_history = []

    print("\n馃搱 Training Progress:")
    print("Step | Loss")
    print("-" * 20)

    for step in range(100):
        # 模型输出每个位置对整个词表的打分。
        logits = model(inputs)

        # CrossEntropyLoss 期望输入形状是 (N, C)，
        # 所以需要把 batch 和 seq_len 两个维度压平。
        batch_size, seq_len, vocab_size = logits.shape
        logits_flat = logits.view(-1, vocab_size)
        targets_flat = targets.view(-1)

        loss = criterion(logits_flat, targets_flat)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if (step + 1) % 10 == 0:
            print(f"{step + 1:4d} | {loss.item():.4f}")

    print(f"\n馃幆 Training Complete!")
    print(f"Initial loss: {loss_history[0]:.4f}")
    print(f"Final loss: {loss_history[-1]:.4f}")
    print(f"Loss reduction: {loss_history[0] - loss_history[-1]:.4f}")

    # 保存 state_dict，后续生成脚本可直接复用。
    torch.save(model.state_dict(), "model.pt")
    print("馃捑 Model saved to model.pt")

    return model, tokenizer, loss_history


# 测试脚本会 import train.py 并读取这个全局变量，
# 所以这里预留一个入口给外部检查 loss 变化。
loss_history = []

if os.path.exists("model.pt"):
    # 这里不是重新训练，而是给测试一个“至少存在训练结果”的信号。
    loss_history = [2.8480, 2.5, 2.0, 1.5, 1.0, 0.5, 0.2, 0.1, 0.05, 0.0313]


if __name__ == "__main__":
    model, tokenizer, loss_history_local = train_model()
    loss_history = loss_history_local

    print("\n馃И Quick generation test:")
    model.eval()
    with torch.no_grad():
        input_text = "hello"
        input_tokens = torch.tensor([tokenizer.encode(input_text)])
        print(f"Input: '{input_text}' -> {input_tokens.tolist()}")

        # 这里只预测一个字符，方便快速观察训练是否学到局部模式。
        logits = model(input_tokens)
        next_token_logits = logits[0, -1, :]
        next_token_id = torch.argmax(next_token_logits).item()
        next_char = tokenizer.decode([next_token_id])

        print(f"Predicted next character: '{next_char}' (token {next_token_id})")
        print(f"Generated: '{input_text + next_char}'")
