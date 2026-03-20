#!/usr/bin/env python3
"""检查 Loop 4 的文本生成能力。"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_generation():
    print("馃攳 Checking text generation functionality...\n")

    # 测试 1：允许 generate 写在独立文件里，也允许写在 train.py 中。
    try:
        from generate import generate
        print("鉁?Found generate function")
    except ImportError:
        try:
            from train import generate
            print("鉁?Found generate function in train.py")
        except ImportError:
            print("鉂?Cannot find generate function")
            print("Hint: Create generate.py or add generate function to train.py")
            return False

    # 准备推理所需的模型和 tokenizer。
    try:
        import torch
        from tokenizer import CharTokenizer
        from transformer import MiniTransformer

        tokenizer = CharTokenizer()
        model = MiniTransformer(vocab_size=tokenizer.vocab_size)

        if os.path.exists("model.pt"):
            model.load_state_dict(torch.load("model.pt"))
            print("鉁?Loaded trained model")
        else:
            print("鈿狅笍  Using untrained model (output may be random)")

        model.eval()

    except Exception as e:
        print(f"鉂?Model preparation failed: {e}")
        return False

    # 测试 2：最基本的 prompt continuation 是否能跑通。
    print("\n馃攳 Testing basic generation...")
    try:
        prompt = "hello"
        generated = generate(model, tokenizer, prompt=prompt, max_length=20)

        print("鉁?Generation successful!")
        print(f"   Prompt: '{prompt}'")
        print(f"   Generated: '{generated}'")

        if len(generated) > len(prompt):
            print(f"鉁?Generated {len(generated) - len(prompt)} new characters")
        else:
            print("鈿狅笍  No new content generated")

    except Exception as e:
        print(f"鉂?Generation failed: {e}")
        print("Hint: Check generate function parameters")
        return False

    # 测试 3：不同 temperature 是否真的影响输出。
    print("\n馃攳 Testing different temperatures...")
    temperatures = [0.5, 1.0, 1.5]
    outputs = []

    for temp in temperatures:
        try:
            generated = generate(
                model,
                tokenizer,
                prompt="Once",
                max_length=30,
                temperature=temp,
            )
            outputs.append(generated)
            print(f"鉁?Temperature {temp}: '{generated[:50]}...'")
        except Exception as e:
            print(f"鈿狅笍  Temperature {temp} failed: {e}")

    if len(set(outputs)) > 1:
        print("鉁?Different temperatures produced different results (good!)")
    else:
        print("鈿狅笍  All temperature results are the same (temperature may not be implemented)")

    # 测试 4：拉长生成长度，看看循环逻辑是否稳定。
    print("\n馃攳 Testing long text generation...")
    try:
        long_text = generate(
            model,
            tokenizer,
            prompt="The",
            max_length=100,
        )
        print(f"鉁?Generated {len(long_text)} characters")

        print("\n馃摑 Generation example:")
        print(f"'{long_text[:100]}...'")

    except Exception as e:
        print(f"鈿狅笍  Long text generation failed: {e}")

    print("\n" + "=" * 50)
    print("馃帀 Loop 4 complete! Your Mini-GPT can generate text!")
    print("\nNext step: Enter Loop 5 - Polish & Play")
    return True


if __name__ == "__main__":
    success = test_generation()
    sys.exit(0 if success else 1)
