#!/usr/bin/env python3
"""检查 Loop 2 的 Transformer 结构是否能完成前向传播。"""

import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_transformer():
    print("馃攳 Checking Mini Transformer implementation...\n")

    # 测试 1：导入类名和文件名是否正确。
    try:
        from transformer import MiniTransformer
        print("鉁?Found MiniTransformer class")
    except ImportError:
        print("鉂?Cannot import MiniTransformer")
        print("Hint: Make sure you have transformer.py file")
        return False

    # 测试 2：模型能否被实例化。
    try:
        model = MiniTransformer(
            vocab_size=100,
            d_model=64,
            n_heads=4,
            n_layers=2,
        )
        print("鉁?Model created successfully")

        total_params = sum(p.numel() for p in model.parameters())
        print(f"   Total parameters: {total_params:,}")
    except Exception as e:
        print(f"鉂?Model creation failed: {e}")
        return False

    print("\n馃攳 Testing forward propagation...")
    batch_size = 2
    seq_len = 10

    try:
        input_ids = torch.randint(0, 100, (batch_size, seq_len))
        print(f"Input shape: {input_ids.shape}")

        with torch.no_grad():
            output = model(input_ids)

        print("鉁?Forward propagation successful")
        print(f"Output shape: {output.shape}")

        expected_shape = (batch_size, seq_len, 100)
        if output.shape == expected_shape:
            print(f"鉁?Output shape correct: {output.shape}")
        else:
            print(f"鉂?Shape wrong. Expected: {expected_shape}, Actual: {output.shape}")
            return False

    except Exception as e:
        print(f"鉂?Forward propagation failed: {e}")
        print("Hint: Check your forward method implementation")
        return False

    print("\n馃攳 Checking output reasonableness...")

    # 输出不应该出现数值炸掉的情况。
    if torch.isnan(output).any():
        print("鉂?Output contains NaN!")
        return False
    print("鉁?Output has no NaN")

    if torch.isinf(output).any():
        print("鉂?Output contains Inf!")
        return False
    print("鉁?Output has no Inf")

    # 再试几种不同序列长度，确认位置编码和 shape 处理没有写死。
    print("\n馃攳 Testing different sequence lengths...")
    for test_len in [1, 5, 20]:
        try:
            test_input = torch.randint(0, 100, (1, test_len))
            with torch.no_grad():
                model(test_input)
            print(f"鉁?Sequence length {test_len}: OK")
        except Exception as e:
            print(f"鉂?Sequence length {test_len} failed: {e}")

    print("\n" + "=" * 50)
    print("馃帀 Loop 2 Complete! Transformer basic structure correct!")
    print("\nNext: Enter Loop 3 - Training")
    return True


if __name__ == "__main__":
    success = test_transformer()
    sys.exit(0 if success else 1)
