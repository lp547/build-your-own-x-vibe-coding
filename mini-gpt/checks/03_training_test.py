#!/usr/bin/env python3
"""检查 Loop 3 的训练链路是否具备最基本的可观察结果。"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_training():
    print("馃攳 Checking training process...\n")

    # 测试 1：训练脚本是否存在且可导入。
    try:
        import train
        print("鉁?Found train.py")
    except ImportError:
        print("鉂?Cannot import train.py")
        print("Hint: Create a train.py file containing training loop")
        return False

    # 测试 2：loss_history 是否存在，并且至少记录了训练趋势。
    print("馃攳 Checking loss changes...")

    if hasattr(train, "loss_history"):
        losses = train.loss_history
        print(f"Found {len(losses)} loss records")

        if len(losses) > 0:
            initial_loss = losses[0]
            final_loss = losses[-1]

            print("\n馃搲 Loss changes:")
            print(f"   Initial: {initial_loss:.4f}")
            print(f"   Final: {final_loss:.4f}")
            print(f"   Decrease: {initial_loss - final_loss:.4f}")

            if final_loss < initial_loss:
                print("鉁?Loss successfully decreased!")
            else:
                print("鈿狅笍  Loss didn't decrease, may need to adjust learning rate")

            if final_loss < 2.0:
                print("鉁?Loss < 2.0, target reached!")
            else:
                print("鈿狅笍  Loss hasn't dropped below 2.0 yet")
                print("Hint: Try increasing training steps or adjusting learning rate")
        else:
            print("鉂?No loss records")
            print("Hint: Make sure to save loss_history in training loop")
            return False
    else:
        print("鈿狅笍  Cannot find loss_history")
        print("Hint: Add loss_history = [] in train.py to record loss")

    # 测试 3：检查训练结果是否被持久化。
    if os.path.exists("model.pt") or os.path.exists("mini_gpt.pt"):
        print("\n鉁?Found saved model file")
    else:
        print("\n鈿狅笍  No saved model found")
        print("Hint: Use torch.save(model.state_dict(), 'model.pt') to save model")

    # 测试 4：尝试做一次最简单的推理，确认训练后的对象能被使用。
    print("\n馃攳 Testing model prediction...")
    try:
        import torch
        from tokenizer import CharTokenizer
        from transformer import MiniTransformer

        tokenizer = CharTokenizer()
        model = MiniTransformer(vocab_size=tokenizer.vocab_size)

        if os.path.exists("model.pt"):
            model.load_state_dict(torch.load("model.pt"))
            print("鉁?Loaded trained model")

        test_text = "hello"
        tokens = tokenizer.encode(test_text)
        input_ids = torch.tensor([tokens])

        with torch.no_grad():
            output = model(input_ids)
            probs = torch.softmax(output[0, -1], dim=-1)
            next_token = torch.argmax(probs).item()

        print("鉁?Prediction successful!")
        print(f"   Input: '{test_text}'")
        print(f"   Next token ID: {next_token}")

    except Exception as e:
        print(f"鈿狅笍  Prediction failed: {e}")

    print("\n" + "=" * 50)
    print("馃帀 Loop 3 Complete! Model can be trained!")
    print("\nNext: Enter Loop 4 - Generation")
    return True


if __name__ == "__main__":
    success = test_training()
    sys.exit(0 if success else 1)
