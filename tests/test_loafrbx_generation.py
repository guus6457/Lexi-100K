from __future__ import annotations

import unittest

import torch

from loafrbx.data import Conversation, encode_conversation, split_name
from loafrbx.model import LoafGRU, ModelConfig
from loafrbx.tokenizer import ASSISTANT_ID, EOS_ID, build_vocabulary, decode, encode, tokenize


class TokenizerTests(unittest.TestCase):
    def test_tokenizes_words_apostrophes_and_punctuation(self) -> None:
        self.assertEqual(tokenize("I'm loafing!"), ["i'm", "loafing", "!"])

    def test_round_trip_is_readable(self) -> None:
        tokens, vocabulary = build_vocabulary(["hello, loaf!"], 32)
        self.assertEqual(decode(encode("hello, loaf!", vocabulary), tokens), "hello, loaf!")


class DataAndModelTests(unittest.TestCase):
    def test_same_prompt_always_has_same_split(self) -> None:
        first = Conversation("a", "x", ({"role": "user", "content": "Hello loaf"},))
        second = Conversation("b", "y", ({"role": "user", "content": "  hello   loaf "},))
        self.assertEqual(split_name(first), split_name(second))

    def test_only_assistant_targets_are_supervised(self) -> None:
        conversation = Conversation(
            "a",
            "x",
            (
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "go sleep"},
            ),
        )
        tokens, vocabulary = build_vocabulary(["hello", "go sleep"], 32)
        sequence, mask = encode_conversation(conversation, vocabulary, 16)
        self.assertEqual(sequence[-1], EOS_ID)
        self.assertEqual(sum(mask), 3)
        self.assertFalse(mask[sequence.index(ASSISTANT_ID)])

    def test_forward_shape_and_parameter_budget(self) -> None:
        config = ModelConfig(vocab_size=2048)
        model = LoafGRU(config)
        logits, hidden = model(torch.zeros((2, 12), dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (2, 12, 2048))
        self.assertEqual(tuple(hidden.shape), (1, 2, config.hidden_dim))
        self.assertLess(sum(parameter.numel() for parameter in model.parameters()), 1_000_000)


if __name__ == "__main__":
    unittest.main()
