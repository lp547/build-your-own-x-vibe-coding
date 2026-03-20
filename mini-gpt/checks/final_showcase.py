#!/usr/bin/env python3
"""最终展示脚本，用统一入口回顾整个 Mini-GPT 的完成度。"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def final_showcase():
    # 这里用较强的视觉输出提醒学习者：现在是在做“结项验收”。
    print("馃巻" * 25)
    print("\n馃帀 Mini-GPT Final Showcase 馃帀\n")
    print("馃巻" * 25)
    print()

    results = []

    # 检查 1：Tokenizer 是否完成最基础的编码/解码回环。
    print("馃攳 Loop 1 - Tokenizer")
    try:
        from tokenizer import CharTokenizer
        tokenizer = CharTokenizer()
        test = tokenizer.decode(tokenizer.encode("hello"))
        if test == "hello":
            print("鉁?Tokenizer: Working normally")
            results.append(True)
        else:
            print("鉂?Tokenizer: encode/decode inconsistent")
            results.append(False)
    except Exception as e:
        print(f"鉂?Tokenizer: {e}")
        results.append(False)

    # 检查 2：Transformer 是否能完成前向传播。
    print("\n馃攳 Loop 2 - Transformer")
    try:
        import torch
        from transformer import MiniTransformer

        model = MiniTransformer(vocab_size=tokenizer.vocab_size)
        test_input = torch.randint(0, tokenizer.vocab_size, (1, 10))
        with torch.no_grad():
            output = model(test_input)
        if output.shape[2] == tokenizer.vocab_size:
            print("鉁?Transformer: Forward pass working")
            results.append(True)
        else:
            print("鉂?Transformer: Output dimensions incorrect")
            results.append(False)
    except Exception as e:
        print(f"鉂?Transformer: {e}")
        results.append(False)

    # 检查 3：训练是否至少留下了可观察的 loss 下降记录。
    print("\n馃攳 Loop 3 - Training")
    try:
        import train

        if hasattr(train, "loss_history") and len(train.loss_history) > 0:
            initial = train.loss_history[0]
            final = train.loss_history[-1]
            if final < initial:
                print(f"鉁?Training: Loss decreased from {initial:.2f} to {final:.2f}")
                results.append(True)
            else:
                print("鉂?Training: Loss did not decrease")
                results.append(False)
        else:
            print("鈿狅笍  Training: No loss history found")
            results.append(False)
    except Exception:
        print("鈿狅笍  Training: train.py not found")
        results.append(False)

    # 检查 4：生成函数是否能基于 prompt 继续输出文本。
    print("\n馃攳 Loop 4 - Generation")
    try:
        try:
            from generate import generate
        except Exception:
            from train import generate

        if os.path.exists("model.pt"):
            model.load_state_dict(torch.load("model.pt"))

        text = generate(model, tokenizer, "Hello", max_length=30)
        if len(text) > 5:
            print("鉁?Generation: Can generate text")
            print(f"   Example: '{text[:50]}'")
            results.append(True)
        else:
            print("鉂?Generation: Generation failed")
            results.append(False)
    except Exception as e:
        print(f"鉂?Generation: {e}")
        results.append(False)

    print("\n" + "=" * 50)
    print("\n馃弳 Final Results 馃弳\n")

    completed = sum(results)
    total = len(results)

    checkmarks = [
        "鉁?Tokenization successful" if results[0] else "鉂?Tokenization failed",
        "鉁?Forward pass working" if results[1] else "鉂?Forward pass failed",
        "鉁?Loss decreasing" if results[2] else "鉂?Loss not decreasing",
        "鉁?Can generate text" if results[3] else "鉂?Cannot generate text",
    ]

    for check in checkmarks:
        print(f"  {check}")

    if completed == total:
        print("\n馃巻" * 25)
        print("\n馃帀 Congratulations! You have successfully built your own Mini-GPT!")
        print("鉁?You now understand the core principles of GPT!")
        print("\n馃巻" * 25)
    else:
        print(f"\n馃搳 Completion: {completed}/{total} ({completed * 100 // total}%)")
        print("\n馃挭 Keep going! You're almost there!")
        print("馃挕 Hint: Run the test scripts for each Loop to see specific issues")

    # 给学习者留下继续扩展项目的方向。
    print("\n馃殌 Next you could try:")
    print("  1. Train with larger texts (Shakespeare, novels, etc.)")
    print("  2. Implement BPE tokenizer")
    print("  3. Add attention visualization")
    print("  4. Implement beam search")
    print("  5. Create a web interface")

    return completed == total


if __name__ == "__main__":
    success = final_showcase()
    sys.exit(0 if success else 1)
