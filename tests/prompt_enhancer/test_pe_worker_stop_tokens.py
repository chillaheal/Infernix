"""The rewrite must stop where the chat template ends the turn.

The shipped Qwen-Image-2.1-PE-I2I checkpoint answers
"<think>...long analysis...<answer JSON>", and generate() is only told to stop by the
``eos_token_id`` in its generation kwargs. Which id that is, is not the same question as
what ``generation_config.json`` says: that file carries 248044, which in this
tokenizer.json is ``<|endoftext|>``, while ``<|im_end|>`` -- the token
``apply_chat_template`` closes the assistant turn with -- is 248046.

So these tests pin the two things that were wrong before: which ids reach generate(), and
that they are derived from the token names rather than from whichever value
``tokenizer.eos_token_id`` happens to answer (this checkpoint's tokenizer_config.json
carries no ``eos_token`` key at all, and a None there leaves generate() with no stop
token, which costs the whole thinking budget).
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.prompt_enhancer.pe_worker import (          # noqa: E402
    Enhancer,
    _stop_token_ids,
)

IM_END_ID = 248046
ENDOFTEXT_ID = 248044
ANSWER = '{"rewritten_prompt": "a prompt", "wh_ratio": "", "ratio_follow": "<image1>"}'


class _Tokenizer:
    def __init__(self, mapping, eos_token_id=None):
        self._mapping = dict(mapping)
        self.eos_token_id = eos_token_id

    def convert_tokens_to_ids(self, token):
        return self._mapping.get(token)

    def decode(self, token_ids, skip_special_tokens=False):
        return ANSWER


class _Processor:
    """The slice of a processor rewrite() touches: the tokenizer, the template, the call."""

    def __init__(self, mapping, eos_token_id=None):
        self.tokenizer = _Tokenizer(mapping, eos_token_id)

    def apply_chat_template(self, *args, **kwargs):
        return "rendered prompt"

    def __call__(self, images=None, text=None, return_tensors=None):
        return _Inputs(input_ids=_Tensor(shape=(1, 3)))


def _processor(mapping, eos_token_id=None):
    return _Processor(mapping, eos_token_id)


FULL_CHECKPOINT = {"<|im_end|>": IM_END_ID, "<|endoftext|>": ENDOFTEXT_ID}


class StopTokenIdsTest(unittest.TestCase):
    def test_names_the_token_the_chat_template_closes_the_turn_with(self):
        # Without 248046 the model keeps generating past the answer, through the budget.
        self.assertIn(IM_END_ID, _stop_token_ids(_processor(FULL_CHECKPOINT)))

    def test_keeps_the_end_of_text_token_the_generation_config_stops_on(self):
        self.assertIn(ENDOFTEXT_ID, _stop_token_ids(_processor(FULL_CHECKPOINT)))

    def test_does_not_ask_the_tokenizer_for_its_eos_at_all(self):
        # The old code read tokenizer.eos_token_id; a None there silently dropped every stop
        # token. A tokenizer whose eos answer is None must still produce the two ids.
        ids = _stop_token_ids(_processor(FULL_CHECKPOINT, eos_token_id=None))
        self.assertEqual(sorted(ids), sorted([IM_END_ID, ENDOFTEXT_ID]))

    def test_lists_each_id_once_when_both_names_map_to_it(self):
        same = {"<|im_end|>": IM_END_ID, "<|endoftext|>": IM_END_ID}
        self.assertEqual(_stop_token_ids(_processor(same)), [IM_END_ID])

    def test_drops_a_name_the_tokenizer_cannot_resolve(self):
        partial = {"<|im_end|>": IM_END_ID, "<|endoftext|>": None}
        self.assertEqual(_stop_token_ids(_processor(partial)), [IM_END_ID])

    def test_refuses_a_tokenizer_with_no_stop_token_at_all(self):
        # Running to max_new_tokens is the defect this guards, so it must not pass quietly.
        with self.assertRaises(ValueError):
            _stop_token_ids(_processor({"<|im_end|>": None, "<|endoftext|>": None}))


class _Tensor:
    def __init__(self, shape):
        self.shape = shape


class _Inputs(dict):
    """What processor(...) hands back: indexable, and .to() lands it on the device."""

    def to(self, *args, **kwargs):
        return self


class _Row(list):
    """One generated sequence: it slices, and it keeps the first dimension rewrite() logs."""

    @property
    def shape(self):
        return (len(self),)

    def __getitem__(self, index):
        value = list.__getitem__(self, index)
        return _Row(value) if isinstance(value, list) else value


class _Model:
    def __init__(self):
        self.device = "cpu"
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [_Row(range(8))]            # out[0][prefill_len:] must slice


class RewriteStopTokenTest(unittest.TestCase):
    """The helper is worthless if rewrite() does not hand its result to generate()."""

    def _enhancer(self):
        enhancer = Enhancer.__new__(Enhancer)
        enhancer._lock = __import__("threading").Lock()
        enhancer._active = 0
        enhancer._model = _Model()
        enhancer._processor = _processor(FULL_CHECKPOINT, eos_token_id=None)
        enhancer.model_dir = "unused"
        enhancer._system_prompt = "shipped system prompt"
        enhancer._logits_stats = {"max_positions": 0, "head_features": 0}
        return enhancer

    def _run(self, enhancer):
        import tools.prompt_enhancer.pe_worker as pe

        picture = types.SimpleNamespace(width=64, height=64)
        real_decode, real_fused = pe._decode_image, pe._fused_full_attention
        pe._decode_image = lambda item, max_pixels: picture
        pe._fused_full_attention = lambda torch_module: (lambda: None)
        try:
            return enhancer.rewrite("make the background grey", ["aGVsbG8="], seed=1)
        finally:
            pe._decode_image, pe._fused_full_attention = real_decode, real_fused

    def test_generate_receives_the_stop_ids(self):
        enhancer = self._enhancer()
        self._run(enhancer)
        kwargs = enhancer._model.calls[0]
        self.assertIn(IM_END_ID, list(kwargs["eos_token_id"]))
        self.assertIn(ENDOFTEXT_ID, list(kwargs["eos_token_id"]))

    def test_generate_is_never_handed_no_stop_token(self):
        # eos_token_id=None is what the attribute read produced; [] is equally wrong -- either
        # way generate() runs the thinking block to max_new_tokens.
        enhancer = self._enhancer()
        self._run(enhancer)
        kwargs = enhancer._model.calls[0]
        self.assertTrue(kwargs.get("eos_token_id"),
                        "generate() was called with no stop token")


if __name__ == "__main__":
    unittest.main()
