"""字符级分词器。

这个项目不实现复杂的 BPE 或 WordPiece，而是用最容易理解的字符级方案：
每个字符都映射成一个整数 ID，再通过反向映射还原回字符串。
这样做的好处是实现简单，适合教学；缺点是序列会更长，表达能力也有限。
"""


class CharTokenizer:
    """把文本和 token ID 互相转换的最小实现。"""

    def __init__(self, text_corpus=None):
        # 这些特殊 token 不一定都会在当前项目中被完整使用，
        # 但真实 NLP 系统里它们很常见，所以这里先保留出来。
        self.special_tokens = ["<pad>", "<unk>", "<eos>"]

        # char_to_id: 字符/特殊 token -> 整数 ID
        # id_to_char: 整数 ID -> 字符/特殊 token
        # 两张表配合使用，分别服务于 encode 和 decode。
        self.char_to_id = {}
        self.id_to_char = {}

        # 特殊 token 永远优先占据最前面的 ID，保证词表结构稳定。
        for i, token in enumerate(self.special_tokens):
            self.char_to_id[token] = i
            self.id_to_char[i] = token

        # 如果调用方没有传语料，就用一段默认文本构建词表。
        # 这样测试脚本直接 CharTokenizer() 也能工作。
        if text_corpus is None:
            text_corpus = "hello world. this is a test. " * 10
        self._build_vocab(text_corpus)

    def _build_vocab(self, text_corpus):
        """扫描语料，把没出现过的字符追加进词表。"""
        # set 去重，sorted 排序，让同一份语料每次构造出的字符顺序一致。
        unique_chars = sorted(set(text_corpus))
        for char in unique_chars:
            if char not in self.char_to_id:
                char_id = len(self.char_to_id)
                self.char_to_id[char] = char_id
                self.id_to_char[char_id] = char

    def encode(self, text):
        """把字符串逐字符转换成 token ID 列表。"""
        tokens = []
        for char in text:
            if char in self.char_to_id:
                tokens.append(self.char_to_id[char])
            else:
                # 如果字符不在词表里，用 <unk> 占位，避免程序报错。
                tokens.append(self.char_to_id["<unk>"])
        return tokens

    def decode(self, tokens):
        """把 token ID 列表重新还原成字符串。"""
        chars = []
        for token_id in tokens:
            if token_id in self.id_to_char:
                chars.append(self.id_to_char[token_id])
            else:
                # 理论上如果 token_id 非法，就退化成 <unk> 字面量。
                chars.append("<unk>")
        return "".join(chars)

    @property
    def vocab_size(self):
        """当前词表大小，模型输出层维度会直接依赖它。"""
        return len(self.char_to_id)


if __name__ == "__main__":
    # 直接运行本文件时，做一个最小示例方便新手观察行为。
    corpus = "hello world this is a test"
    tokenizer = CharTokenizer(corpus)

    text = "hello"
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print(f"Original text: '{text}'")
    print(f"Encoded: {encoded}")
    print(f"Decoded: '{decoded}'")
    print(f"Vocab size: {tokenizer.vocab_size}")

    print("\nVocabulary mapping:")
    for char, char_id in sorted(tokenizer.char_to_id.items(), key=lambda x: x[1]):
        print(f"'{char}' -> {char_id}")
