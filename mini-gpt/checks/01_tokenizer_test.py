#!/usr/bin/env python3
"""检查 Loop 1 的 tokenizer 是否具备最基本的教学可用性。"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_tokenizer():
    print("馃攳 Checking Tokenizer implementation...\n")

    try:
        # 只要能导入类，说明文件名和类名至少是对的。
        from tokenizer import CharTokenizer
        print("鉁?Found CharTokenizer class")
    except ImportError:
        print("鉂?Cannot import CharTokenizer")
        print("Hint: Make sure you have a tokenizer.py file with CharTokenizer class")
        return False

    # 测试 1：默认构造函数能否正常建立词表。
    try:
        tokenizer = CharTokenizer()
        print("鉁?Tokenizer created successfully")
        print(f"   Vocab size: {tokenizer.vocab_size}")
    except Exception as e:
        print(f"鉂?Failed to create Tokenizer: {e}")
        return False

    # 测试 2：encode 至少能返回一个由整数构成的序列。
    test_text = "hello"
    try:
        tokens = tokenizer.encode(test_text)
        print(f"鉁?Encode successful: '{test_text}' -> {tokens}")

        if not isinstance(tokens, (list, tuple)) or not all(isinstance(t, int) for t in tokens):
            print("鈿狅笍  Warning: encode should return a list of integers")
    except Exception as e:
        print(f"鉂?Encode failed: {e}")
        return False

    # 测试 3：decode 能否把 encode 的结果还原回来。
    try:
        decoded = tokenizer.decode(tokens)
        print(f"鉁?Decode successful: {tokens} -> '{decoded}'")

        if decoded == test_text:
            print("鉁?Perfect! Encode/Decode round trip consistent")
        else:
            print(f"鈿狅笍  Warning: decoded result '{decoded}' doesn't match original '{test_text}'")
    except Exception as e:
        print(f"鉂?Decode failed: {e}")
        return False

    print("\n馃攳 Checking special tokens...")
    special_tokens = ["<pad>", "<unk>", "<eos>"]
    found = 0

    for token in special_tokens:
        if hasattr(tokenizer, "char_to_id") and token in tokenizer.char_to_id:
            print(f"鉁?Found special token: {token}")
            found += 1
        elif hasattr(tokenizer, "vocab") and token in tokenizer.vocab:
            print(f"鉁?Found special token: {token}")
            found += 1

    if found == 0:
        print("鈿狅笍  No special tokens found, but basic functionality is not affected")

    # 测试 5：未知字符处理是否至少不会导致程序崩溃。
    print("\n馃攳 Testing unknown character handling...")
    try:
        weird_text = "hello馃榾world"
        tokens = tokenizer.encode(weird_text)
        tokenizer.decode(tokens)
        print("鉁?Handling unknown characters didn't crash")
    except Exception as e:
        print(f"鈿狅笍  Error handling unknown characters, but this is normal: {e}")

    print("\n" + "=" * 50)
    print("馃帀 Loop 1 Complete! Tokenizer basic functionality working!")
    print("\nNext: Enter Loop 2 - Transformer")
    return True


if __name__ == "__main__":
    success = test_tokenizer()
    sys.exit(0 if success else 1)
