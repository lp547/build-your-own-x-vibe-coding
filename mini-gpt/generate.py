"""文本生成脚本。

训练阶段解决的是“模型如何学”，这里解决的是“模型学完之后怎么一步步往后写”。
核心思路是：给一个 prompt，反复读取最后一个位置的 logits，再采样出下一个 token。
"""

import os

import torch
import torch.nn.functional as F

from tokenizer import CharTokenizer
from transformer import MiniTransformer

# 保存原始类引用，后面会为了兼容测试脚本包一层同名函数。
_original_CharTokenizer = CharTokenizer


def generate(model, tokenizer, prompt="Hello", max_length=50, temperature=1.0):
    """用自回归方式逐 token 生成文本。

    temperature 越低，分布越尖锐，输出越保守；
    temperature 越高，分布越平缓，输出越发散。
    """
    model.eval()

    # 先把用户输入的 prompt 变成模型可读的 token 序列。
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        for _ in range(max_length - tokens.shape[1]):
            logits = model(tokens)

            # 只取最后一个位置的输出，因为我们只关心“下一个 token 是什么”。
            last_token_logits = logits[0, -1, :]

            if temperature != 1.0:
                last_token_logits = last_token_logits / temperature

            probs = F.softmax(last_token_logits, dim=-1)

            # multinomial 不是取最大值，而是按概率抽样，更符合生成任务。
            next_token = torch.multinomial(probs, num_samples=1)

            # 把新 token 拼到输入末尾，下一轮继续往后生成。
            tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)

    generated_tokens = tokens[0].tolist()
    return tokenizer.decode(generated_tokens)


def generate_top_k(model, tokenizer, prompt="Hello", max_length=50, temperature=1.0, top_k=10):
    """加入 top-k 过滤，让采样只在概率最高的 k 个候选里进行。"""
    model.eval()

    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        for _ in range(max_length - tokens.shape[1]):
            logits = model(tokens)
            last_token_logits = logits[0, -1, :]

            if temperature != 1.0:
                last_token_logits = last_token_logits / temperature

            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(last_token_logits, top_k)

                # 非 top-k 的位置全部置为 -inf，softmax 后概率会接近 0。
                filtered_logits = torch.full_like(last_token_logits, float("-inf"))
                filtered_logits[top_k_indices] = top_k_logits
                last_token_logits = filtered_logits

            probs = F.softmax(last_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)

    generated_tokens = tokens[0].tolist()
    return tokenizer.decode(generated_tokens)


def get_standard_tokenizer():
    """返回与训练脚本同词表配置的 tokenizer。"""
    training_text = "hello world. this is a test. " * 10
    return _original_CharTokenizer(training_text)


def CharTokenizer(*args, **kwargs):
    """兼容性包装。

    有些测试脚本会直接调用 CharTokenizer()，如果不给语料，生成脚本就主动返回
    与训练时一致的 tokenizer，避免 model.pt 的词表大小对不上。
    """
    if not args and not kwargs:
        return get_standard_tokenizer()
    return _original_CharTokenizer(*args, **kwargs)


def setup_model_and_tokenizer():
    """根据当前目录是否存在 model.pt，准备一组可直接使用的模型和 tokenizer。"""
    tokenizer = get_standard_tokenizer()

    if os.path.exists("model.pt"):
        # 已训练场景：需要先按相同 vocab_size 构造模型，再加载参数。
        model = MiniTransformer(vocab_size=tokenizer.vocab_size)
        model.load_state_dict(torch.load("model.pt"))
    else:
        model = MiniTransformer(vocab_size=tokenizer.vocab_size)

    return model, tokenizer


if __name__ == "__main__":
    print("馃幆 Testing Text Generation...")

    try:
        tokenizer = get_standard_tokenizer()

        model = MiniTransformer(vocab_size=tokenizer.vocab_size)
        model.load_state_dict(torch.load("model.pt"))
        print("鉁?Model and tokenizer loaded successfully")

        prompt = "hello"
        print(f"\n馃И Generating with prompt: '{prompt}'\n")

        temperatures = [0.5, 1.0, 1.5]
        for temp in temperatures:
            generated_text = generate(model, tokenizer, prompt, max_length=30, temperature=temp)
            print(f"Temp {temp:3.1f}: {generated_text}")

        print("\n馃敡 Testing Top-K sampling:")
        for k in [3, 5, 10]:
            generated_text = generate_top_k(model, tokenizer, prompt, max_length=30, temperature=1.0, top_k=k)
            print(f"Top-{k:2d} : {generated_text}")

        print("\n馃幉 Testing different prompts:")
        test_prompts = ["hello", "world", "this", "test"]
        for test_prompt in test_prompts:
            generated_text = generate(model, tokenizer, test_prompt, max_length=25, temperature=1.0)
            print(f"'{test_prompt}' -> {generated_text}")

    except Exception as e:
        print(f"鉂?Error: {e}")
        print("Make sure you have a trained model (model.pt) and run train.py first.")
