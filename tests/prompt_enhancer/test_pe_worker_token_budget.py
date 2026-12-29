"""The rewrite's token budget has to be settable per run, and the log has to report the one that ran.

The rewrite is a 9B model writing a three-field JSON object, and it thinks first. Measured on the card,
the decode costs 48.3 ms per generated token, and a real edit request produced 2346 of them: 113.2 s of
the 257.2 s request, for an answer whose JSON body is a few hundred tokens. Every 100 generated tokens
cost 4.8 s, so the cap is the lever -- and the shipped 24000 is a ceiling, not a target.

To measure the cap against the golden set, a run has to be able to set it (PE_MAX_NEW_TOKENS) and the
report has to say what was used: the release README's rule for EDIT_SAMPLING is that the log line and
the generate() call cannot disagree, and a cap that only one of them sees would make every A/B number
unreadable. So this pins three things: the shipped budget when nothing overrides it, the override, and
that rewrite() hands generate() the same budget it reports back.
"""

from __future__ import annotations

import os
import sys
import threading
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.prompt_enhancer.pe_worker as pe           # noqa: E402
from tools.prompt_enhancer.pe_worker import (          # noqa: E402
    EDIT_SAMPLING,
    Enhancer,
    edit_sampling,
)

SHIPPED_BUDGET = 24000
ANSWER = '{"rewritten_prompt": "a prompt", "wh_ratio": "", "ratio_follow": "<image1>"}'
IM_END_ID, ENDOFTEXT_ID = 248046, 248044


class _Tensor:
    def __init__(self, shape):
        self.shape = shape


class _Inputs(dict):
    def to(self, *args, **kwargs):
        return self


class _Row(list):
    @property
    def shape(self):
        return (len(self),)

    def __getitem__(self, index):
        value = list.__getitem__(self, index)
        return _Row(value) if isinstance(value, list) else value


class _Tokenizer:
    eos_token_id = None

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": IM_END_ID, "<|endoftext|>": ENDOFTEXT_ID}.get(token)

    def decode(self, token_ids, skip_special_tokens=False):
        return ANSWER


class _Processor:
    tokenizer = _Tokenizer()

    def apply_chat_template(self, *args, **kwargs):
        return "rendered prompt"

    def __call__(self, images=None, text=None, return_tensors=None):
        return _Inputs(input_ids=_Tensor(shape=(1, 3)))


class _Model:
    def __init__(self):
        self.device = "cpu"
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [_Row(range(8))]


class EditSamplingTest(unittest.TestCase):
    def setUp(self):
        os.environ.pop("PE_MAX_NEW_TOKENS", None)

    def tearDown(self):
        os.environ.pop("PE_MAX_NEW_TOKENS", None)

    def test_ships_the_release_budget_when_nothing_overrides_it(self):
        self.assertEqual(edit_sampling()["max_new_tokens"], SHIPPED_BUDGET)
        self.assertEqual(EDIT_SAMPLING["max_new_tokens"], SHIPPED_BUDGET)

    def test_a_run_can_cap_the_budget_and_everything_sees_the_cap(self):
        # The A/B run sets 512; the generate() call and the report must both carry 512.
        os.environ["PE_MAX_NEW_TOKENS"] = "512"
        self.assertEqual(edit_sampling()["max_new_tokens"], 512)

    def test_the_cap_leaves_the_rest_of_the_release_sampling_alone(self):
        os.environ["PE_MAX_NEW_TOKENS"] = "512"
        capped = edit_sampling()
        for key in ("do_sample", "temperature", "top_p", "top_k", "min_p"):
            self.assertEqual(capped[key], EDIT_SAMPLING[key])

    def test_refuses_a_cap_that_is_not_a_positive_integer(self):
        # "0" would hand generate() a budget of nothing, and a typo like "5120 " must not run a
        # whole window's measurements on a value nobody meant.
        for value in ("0", "-5", "abc", ""):
            os.environ["PE_MAX_NEW_TOKENS"] = value
            with self.assertRaises(ValueError, msg=value):
                edit_sampling()


class RewriteReportsWhatItRanTest(unittest.TestCase):
    def _run(self, enhancer):
        picture = types.SimpleNamespace(width=64, height=64)
        real_decode, real_fused = pe._decode_image, pe._fused_full_attention
        pe._decode_image = lambda item, max_pixels: picture
        pe._fused_full_attention = lambda torch_module: (lambda: None)
        try:
            return enhancer.rewrite("make the background grey", ["aGVsbG8="], seed=7)
        finally:
            pe._decode_image, pe._fused_full_attention = real_decode, real_fused

    def _enhancer(self):
        enhancer = Enhancer.__new__(Enhancer)
        enhancer._lock = threading.Lock()
        enhancer._active = 0
        enhancer._model = _Model()
        enhancer._processor = _Processor()
        enhancer.model_dir = "unused"
        enhancer._system_prompt = "shipped system prompt"
        enhancer._logits_stats = {"max_positions": 0, "head_features": 0}
        return enhancer

    def test_generate_and_the_report_carry_the_same_budget(self):
        os.environ.pop("PE_MAX_NEW_TOKENS", None)
        enhancer = self._enhancer()
        answer = self._run(enhancer)
        calls = enhancer._model.calls
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["max_new_tokens"], SHIPPED_BUDGET)
        self.assertEqual(answer["sampling"]["max_new_tokens"], SHIPPED_BUDGET)

    def test_under_a_cap_generate_and_the_report_carry_the_cap(self):
        os.environ["PE_MAX_NEW_TOKENS"] = "512"
        try:
            enhancer = self._enhancer()
            answer = self._run(enhancer)
            self.assertEqual(enhancer._model.calls[0]["max_new_tokens"], 512)
            self.assertEqual(answer["sampling"]["max_new_tokens"], 512)
        finally:
            os.environ.pop("PE_MAX_NEW_TOKENS", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
