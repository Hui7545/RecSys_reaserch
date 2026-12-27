"""Compare unpruned trie decoding with exhaustive T5 path scoring on a tiny catalog."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from transformers import T5Config, T5ForConditionalGeneration

from decode import beam_search, catalog_trie
from rescore import score_paths


class DecodeTest(unittest.TestCase):
    def test_complete_paths_match_exhaustive_search(self):
        torch.manual_seed(42)
        config = T5Config(vocab_size=48, d_model=16, d_ff=32, d_kv=8, num_heads=2, num_layers=1,
                          num_decoder_layers=1, pad_token_id=0, eos_token_id=47, decoder_start_token_id=0)
        # Uneven branches, reused leaf codes, and catalog order different from trie order.
        items = list(range(15))[::-1]
        codes = {i: (1 + i // 10, 3 + i // 8, 6 + i // 6, 10 + i // 4, 16 + i % 4) for i in items}
        model = SimpleNamespace(t5=T5ForConditionalGeneration(config).eval(),
                                tokenizer=SimpleNamespace(item2tokens=codes, eos_token=47))
        trie = catalog_trie(model, items, "cpu")
        ids = torch.tensor([[40, 41, 47, 0], [42, 43, 44, 47]])
        mask = ids.ne(0).long()
        paths = torch.tensor([codes[item] for item in items]).expand(2, -1, -1)
        full = score_paths(model, ids, mask, paths)
        for use_prior in (True, False):
            weight = 0.3 if use_prior else 1.0
            mass = np.ones((2, len(items)), dtype=np.float32)
            if use_prior:
                mass[0] = np.arange(1, len(items) + 1)
                mass[1] = mass[0, ::-1]
                mass /= mass.sum(axis=1, keepdims=True)
            # One entire first-level branch is unavailable for the first user.
            mass[0, :5] = 0
            mass[1, -2:] = 0
            scores = weight * full + torch.from_numpy(mass).log()
            best, expected = scores.topk(10, dim=1)
            pred, log_p, actual = beam_search(model, trie, ids, mask, mass, 20, weight,
                                               prior_enabled=use_prior)
            torch.testing.assert_close(pred, expected)
            torch.testing.assert_close(log_p, full.gather(1, expected))
            torch.testing.assert_close(actual, best)


if __name__ == "__main__":
    unittest.main()
