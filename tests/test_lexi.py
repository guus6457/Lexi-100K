from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch

from lexi.data import build_vocabulary, generate_examples
from lexi.benchmark_cases import CASES
from lexi.export_luau import dequantize, export_model, quantize_symmetric
from lexi.model import KeywordTagger, ModelConfig, encode_examples
from lexi.schema import LABELS
from lexi.tokenization import character_ngrams, fnv1a_32, ngram_bucket_ids, tokenize


class TokenizationTests(unittest.TestCase):
    def test_preserves_surface_and_offsets(self) -> None:
        tokens = tokenize("I ate a banana today!")
        self.assertEqual([token.text for token in tokens], ["I", "ate", "a", "banana", "today"])
        self.assertEqual((tokens[3].start, tokens[3].finish), (8, 14))

    def test_apostrophe_is_one_token(self) -> None:
        self.assertEqual([token.normalized for token in tokenize("I'm ready")], ["i'm", "ready"])

    def test_hash_and_ngrams_are_stable(self) -> None:
        self.assertEqual(fnv1a_32("^ba"), 1_690_973_608)
        self.assertEqual(character_ngrams("cat")[:3], ["^ca", "cat", "at$"])
        self.assertTrue(all(bucket > 0 for bucket in ngram_bucket_ids("banana", 4096)))


class DataAndModelTests(unittest.TestCase):
    def test_benchmark_keywords_exist_in_their_sentences(self) -> None:
        for case in CASES:
            words = {token.normalized for token in tokenize(case.text)}
            self.assertTrue(set(case.keywords) <= words, case.text)

    def test_generated_labels_align(self) -> None:
        examples = generate_examples(100, 10)
        self.assertTrue(all(len(example.tokens) == len(example.labels) for example in examples))
        self.assertGreater(sum(sum(example.labels) for example in examples), 0)

    def test_generation_is_deterministic(self) -> None:
        self.assertEqual(generate_examples(50, 42), generate_examples(50, 42))

    def test_forward_shape_and_padding(self) -> None:
        examples = generate_examples(4, 11)
        vocabulary = build_vocabulary(examples)
        config = ModelConfig(ngram_buckets=64, max_tokens=12)
        model = KeywordTagger(len(vocabulary), config)
        words, ngrams, labels, mask = encode_examples(examples, vocabulary, config)
        logits = model(words, ngrams)
        self.assertEqual(tuple(logits.shape), (4, 12, len(LABELS)))
        self.assertEqual(labels.shape, mask.shape)

    def test_int8_quantization_error_is_bounded(self) -> None:
        values = torch.linspace(-2.0, 2.0, 1_000)
        quantized, scale = quantize_symmetric(values)
        restored = dequantize(quantized, scale)
        self.assertLessEqual(float(np.max(np.abs(restored - values.numpy()))), scale / 2 + 1e-6)

    def test_export_assembles_large_tensors_without_concat_expression(self) -> None:
        examples = generate_examples(4, 12)
        vocabulary = build_vocabulary(examples)
        model = KeywordTagger(len(vocabulary), ModelConfig(ngram_buckets=256))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "ModelWeights.lua"
            export_model(model, vocabulary, output)
            source = output.read_text(encoding="utf-8")
        self.assertIn("tensorData.ngramEmbedding", source)
        self.assertNotIn('" ..\n', source)


if __name__ == "__main__":
    unittest.main()
