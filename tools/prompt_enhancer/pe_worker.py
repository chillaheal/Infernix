"""PE-I2I prompt-enhancer sidecar for the Infernix image-edit route.

One process, one checkpoint, loopback HTTP. The checkpoint is the shipped
Qwen/Qwen-Image-2.1-PE-I2I: a fine-tuned Qwen3.5-VL 9B (model_type qwen3_5,
Qwen3_5ForConditionalGeneration) that reads the instruction AND the source
pictures and answers the JSON object {rewritten_prompt, wh_ratio, ratio_follow}.
It is a different checkpoint from the chat model and from the image artifact's
own vision tower, so it is a separate process here rather than a template on a
tower that was never trained against its system prompt.

The model is loaded lazily and released on request: the RTX 5090 in this
deployment never holds the resident LLM, the enhancer and the DiT at once. The
serve side calls /load inside its image-job interlude and /unload when the batch
is done. Nothing is cached on disk; a request carries its pictures as base64.

Endpoints (all JSON, all 127.0.0.1 only):
  GET  /health   {"state","model_dir","loaded","device","free_mib",
                  "reserved_mib","allocated_mib","peak_reserved_mib","peak_allocated_mib"}
  POST /load     {"ok":true,"weight_bytes":...}      idempotent
  POST /unload   {"ok":true,"freed_mib":...,"reserved_mib":...,"allocated_mib":...}
                 Releases the card whether or not the weights are in this process right now: a
                 reservation stranded by an earlier release is what this has to reclaim too.
  POST /rewrite  {"prompt":...,"images":[b64,...],"seed":42}
              -> {"ok","rewritten_prompt","wh_ratio","ratio_follow",
                  "thinking","parse_ok","seconds","error"}

Sampling is the release's own production setting for the edit task
(image-edit/refs/q21_prompt_rewrite_README.md:175-197): temperature 1.0,
top_p 0.95, top_k 20, min_p 0, presence_penalty 0, max_new_tokens 24000,
thinking ON (required -- both checkpoints were trained with a think block).
presence_penalty 0 is the edit task's value; t2i's 1.5 would need a
LogitsProcessor here because transformers has no native presence penalty.

Usage:
  python pe_worker.py --model-dir <dir with config.json + system_prompt.txt>
                      [--port 8899] [--parent-pid N] [--idle-unload-sec 180]
"""

from __future__ import annotations

import argparse
import base64
import binascii
import gc
import http.server
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import warnings

# What this process costs the card is the number serve is asked to promise before it loads it, so the
# allocator must not be what inflates it: a generate() that grows reserves a fresh block per new tensor
# size and strands the gaps between them. Expandable segments hand those gaps back to the driver.
# Set before torch is imported -- this module imports torch lazily inside the handlers, so a
# module-level default always wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MAX_IMAGES = 8            # the route caps references too; this is the worker's own ceiling
# What a released sidecar owes the card: nothing. These bound the retry around the release, because one
# pass is not enough -- measured, serve's /unload 0.8 s after generate() returned left 17978 MiB
# reserved with 32 MiB allocated (the rewrite's last kernels had not retired, so the caching allocator
# was not allowed to cudaFree any of it), and a later release reclaimed every byte. A pass per fifth of a
# second over a couple of seconds is cheap next to the 20 s the load costs; a stranded 17.5 GiB is what
# made every later image job refuse with image_vram_insufficient.
RELEASE_FLOOR_MIB = 256
RELEASE_TRIES = 24
RELEASE_SETTLE_SEC = 0.5
MAX_IMAGE_BYTES = 32 << 20
MAX_PROMPT_CHARS = 8000
# The shipped processor has NO upper bound: processor_config.json asks for
# size.longest_edge = 16777216 pixels, so a 12 MP phone photo is fed to the vision tower at 12 MP and
# becomes ~12k merged tokens. The cost of that lands on the card at the exact moment serve has already
# promised the rest of it to the DiT, so the picture's own resolution would decide whether an edit
# request fits -- an answer nobody can predict from the API. The enhancer only has to SEE the picture
# well enough to name what changes: 1.25 MP is about 1280x1000, above what the DiT itself is ever
# asked to draw at, and keeps the vision cost inside the reservation. 0 turns the cap off.
MAX_IMAGE_PIXELS = 1_250_000
EDIT_FIELDS = ("rewritten_prompt", "wh_ratio", "ratio_follow")

# The edit task's production sampling, per the release README. Kept as one dict
# so a run's log line and the generate() call cannot disagree about what was used.
EDIT_SAMPLING = {
    "do_sample": True,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "max_new_tokens": 24000,
}

# The shipped 24000 is a ceiling, not a target. Measured on the card, the rewrite decodes at 48.3 ms per
# generated token and a real edit request produced 2346 of them -- 113.2 s of a 257.2 s request -- for an
# answer whose JSON body is a few hundred tokens, so the thinking block is what the budget is paying
# for. A run measures a smaller budget by setting PE_MAX_NEW_TOKENS in the worker's environment (the
# blackout window's script starts the worker, so it owns the knob); every 100 generated tokens is 4.8 s.
def edit_sampling() -> dict:
    """The release sampling for THIS run, with PE_MAX_NEW_TOKENS applied when the run sets it.

    One function, read once per rewrite and handed to generate() and to the report, so the log line and
    the call cannot disagree about the budget -- an A/B run whose report names a value generate() never
    saw is a measurement nobody can read.
    """
    sampling = dict(EDIT_SAMPLING)
    if "PE_MAX_NEW_TOKENS" not in os.environ:
        return sampling
    raw = (os.environ.get("PE_MAX_NEW_TOKENS") or "").strip()
    if not raw:
        raise ValueError("PE_MAX_NEW_TOKENS is set but empty")
    try:
        budget = int(raw)
    except ValueError:
        raise ValueError("PE_MAX_NEW_TOKENS is not an integer: %r" % (raw,)) from None
    if budget <= 0:
        raise ValueError("PE_MAX_NEW_TOKENS must be a positive token budget, got %d" % budget)
    sampling["max_new_tokens"] = budget
    return sampling

# The two ids generate() has to stop on, named rather than read: this checkpoint's
# generation_config.json stops on 248044, which tokenizer.json calls <|endoftext|>, while the
# token apply_chat_template closes the assistant turn with is <|im_end|> at 248046. Neither is
# reachable through tokenizer.eos_token_id here -- tokenizer_config.json carries no eos_token
# key, and a None there left generate() with no stop token, so the required thinking block ran
# to max_new_tokens. Enumerating both costs nothing per step and does not depend on which
# value a given transformers answers with.
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def _stop_token_ids(processor) -> list:
    """Every id generate() must stop on, derived from the token names."""
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("the processor carries no tokenizer to name the stop tokens in")
    ids = []
    for token in STOP_TOKENS:
        value = tokenizer.convert_tokens_to_ids(token)
        if isinstance(value, int) and value > 0 and value not in ids:
            ids.append(value)
    if not ids:
        # No stop token is the defect this exists to prevent: the rewrite would spend the whole
        # budget instead of ending at the answer, and parse the thinking block as the answer.
        raise ValueError("the tokenizer resolves neither stop token")
    return ids

log = logging.getLogger("pe_worker")


def _single_position_logits(model) -> dict:
    """Hand only the last position to the language head, and record how many it was handed.

    The hypothesis this was written for: transformers narrows the logits to the final row only from
    the second step on, so a prefill that ran the whole prompt through lm_head would materialise a
    few thousand rows of a 248320-wide vocabulary -- about 1.7 GiB of bf16, doubled again by the
    float32 softmax in sampling. Measured, it is not what happens: one real 5118-token edit gave
    max_positions = 1 and 23654 MiB against 23659 MiB with the slice removed (_p10_fix.json), so
    prefill logits cost nothing here and the memory above the weights was the attention backend.
    The slice stays as the guard -- if a future transformers stops honouring logits_to_keep in
    prepare_inputs_for_generation, this is what keeps the prefill off the head -- and
    max_positions is what proves it next time. Nothing else in this process reads the head, so the
    narrower answer is the same answer.

    Returns the stats AND an undo. The undo matters for more than tidiness: the instance attribute
    holds the closure, the closure holds ``original``, and ``original`` is a bound method of the very
    module it was taken from -- a cycle that keeps the head's weights reachable after the last name for
    the model goes away, so unload()'s empty_cache() finds no unused block to hand back. Deleting the
    instance attribute is what breaks it.
    """
    import weakref

    stats = {"wrapped": False, "max_positions": 0, "head_features": 0}
    head = getattr(model, "lm_head", None)
    if head is None or not callable(getattr(head, "forward", None)):
        log.warning("no lm_head on %s: the prefill pays full logits", type(model).__name__)
        return stats, None
    # A WEAK reference to the head and the CLASS's own forward, not ``original = head.forward``: a bound
    # method is a strong reference to the module, so the closure the patch installs on the instance kept
    # the 248320 x 4096 lm_head weight -- 1940 MiB -- alive through unload() no matter what was deleted.
    # Live blocks cannot be cudaFree'd, so /unload answered ok with 17978 MiB still reserved and serve
    # was left 5216 MiB to yield for a picture that needed 4915 MiB, which is how an edit refused with
    # image_vram_insufficient on a card that had nothing else on it.
    head_ref = weakref.ref(head)
    real = type(head).forward

    def forward(hidden_states, *args, **kwargs):
        if hidden_states.dim() == 3:
            stats["max_positions"] = max(stats["max_positions"], int(hidden_states.shape[1]))
            # The head's input width (hidden_size), not the vocabulary: this is what the head is
            # handed, and it is what tells a later reader whether the slice was reached at all.
            stats["head_features"] = int(hidden_states.shape[-1])
            if hidden_states.shape[1] > 1:
                hidden_states = hidden_states[:, -1:, :]
        target = head_ref()
        if target is None:
            raise RuntimeError("lm_head was released before its forward ran")
        return real(target, hidden_states, *args, **kwargs)

    head.forward = forward
    stats["wrapped"] = True

    def undo():
        try:
            del head.forward                 # back to the class's own forward, and the cycle dies
        except AttributeError:
            pass

    return stats, undo


def _fused_full_attention(torch):
    """Keep the full-attention layers out of the math backend, which owns the prefill peak.

    Measured, not assumed (_p10_owner.json, _p10_sdpa2.json, _p10_lever.json): the language model's
    attention reaches scaled_dot_product_attention as query [1,16,5118,256] against 4-head key and
    value with enable_gqa set -- transformers/integrations/sdpa_attention.py:57-62 hands it over
    that way whenever the mask is None (use_gqa_in_sdpa at :28-37). This torch build refuses GQA in
    both fused kernels ("both fused kernels require query, key and value to have the same
    num_heads", "Torch was not compiled with flash attention", "head_dim should be no more than
    128" for cuDNN), so every call falls through to math and materialises the score matrix in fp32:
    5118*5118*16*4 = 1600 MiB per block, several live at once, which is the ~4.4 GiB above the
    weights that made an edit request refuse with image_vram_insufficient. Forcing the backends
    without repeating the heads only turns the math pass into "No available kernel". The shape the
    fused kernels do accept is heads repeated out and no enable_gqa, and that same shape cost 384
    MiB in 0.02 s in _p10_sdpa2.json.

    So wrap the function for the duration of one generate(): repeat the key/value heads when they
    differ from the query's, drop enable_gqa, and ask for cuDNN then the memory-efficient kernel.
    If no fused kernel will take the call, run that call under torch's own policy instead of
    refusing the rewrite -- a slow rewrite is worth more than a failed one. Returns the undo.
    """
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    real = F.scaled_dot_product_attention
    backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]

    def wrapped(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                scale=None, **kwargs):
        wanted = bool(kwargs.pop("enable_gqa", False))
        heads = int(query.shape[1])
        kv_heads = int(key.shape[1])
        if wanted and kv_heads and heads != kv_heads and heads % kv_heads == 0:
            groups = heads // kv_heads
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
        elif wanted:
            kwargs["enable_gqa"] = True           # nothing clean to repeat: leave it to torch

        def call():
            return real(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                        scale=scale, is_causal=is_causal, **kwargs)

        try:
            with sdpa_kernel(backends, set_priority=True):
                return call()
        except RuntimeError as exc:
            if "No available kernel" not in str(exc):
                raise
            log.info("no fused kernel for %s x %s heads, falling back to torch's policy",
                     list(query.shape), [heads, kv_heads])
            return call()

    F.scaled_dot_product_attention = wrapped

    def undo():
        F.scaled_dot_product_attention = real

    return undo


def _referrer_name(ref) -> str:
    """Say what a gc referrer IS, so the release log names the owner of a tensor instead of counting it.

    gc.get_referrers answers with closures, cells, frames and dicts as often as with objects, and those
    are precisely the ones that identify a stray captured reference -- so they are named, not filtered
    out of the report the way a first version of this filter did.
    """
    kind = type(ref).__name__
    try:
        if kind == "function":
            code = ref.__code__
            name = code.co_filename.replace("\\", "/").rsplit("/", 1)[-1]
            return "func:%s@%s:%d" % (ref.__qualname__, name, code.co_firstlineno)
        if kind == "method":
            return "method:%s" % ref.__func__.__qualname__
        if kind == "frame":
            code = ref.f_code
            name = code.co_filename.replace("\\", "/").rsplit("/", 1)[-1]
            return "frame:%s@%s:%d" % (code.co_name, name, ref.f_lineno)
        if kind == "module":
            return "module:%s" % getattr(ref, "__name__", "?")
        if kind == "builtin_function_or_method":
            return "builtin:%s" % getattr(ref, "__name__", "?")
    except Exception:                                           # noqa: BLE001 - diagnostics only
        pass
    return kind


def _from_pretrained(cls, model_dir: str, load_kwargs: dict):
    """from_pretrained, tolerant of the transformers 4 -> 5 dtype/torch_dtype rename.

    The single reason this is a function and not inline: the pre-quantized meta-init and the BF16
    load build different load_kwargs, and both have to survive the same rename. Duplicating the
    try/except invites them to drift on the fallback, which is the one branch a card shortage forces.
    """
    try:
        return cls.from_pretrained(model_dir, **load_kwargs)
    except TypeError as exc:                                 # transformers < 5 used torch_dtype
        if "dtype" not in str(exc):
            raise
        swapped = dict(load_kwargs)
        if "dtype" in swapped:
            swapped["torch_dtype"] = swapped.pop("dtype")
        return cls.from_pretrained(model_dir, **swapped)


MANIFEST_NAME = "quant_manifest.json"
QUANT_WEIGHTS_FILE = "quant.safetensors"
_INT8_LINEAR = None          # the cached class int8_linear_class() builds, once torch is in the process


def quantize_linear_weight(weight):
    """Symmetric per-output-channel int8 of one nn.Linear weight: returns (code, scale).

    One scale per output row (dim 0 of a [out, in] weight), so a row dominated by one outlier does not
    flatten the rest of its own row -- the per-tensor variant is what makes int8 weight-only visibly
    damage a long chain of thought. The 1e-8 floor is for an all-zero row, whose scale would otherwise
    be 0 and whose division would put NaN in the weights. The code is kept |q| <= 127, which is exact in
    bf16, so Int8Linear's dequantization adds no rounding of its own: the only loss is the grid step,
    scale/2 per element, which is what tests/prompt_enhancer/test_pe_worker_int8.py pins.
    """
    import torch

    source = weight.to(torch.float32)
    scale = source.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    code = torch.round(source / scale).clamp_(-127, 127).to(torch.int8)
    return code, scale


def release_parameters(model) -> dict:
    """Empty every module's _parameters and _buffers dictionaries in the graph, and report the counts.

    An nn.Module holds its weights in instance dictionaries -- module.__dict__["_parameters"]["weight"],
    module.__dict__["_buffers"] -- and the measured chain of the tensor that survives this worker's
    release ends exactly there (PE_LEAK_DIAG, 2026-12-28 20:27): "dict --[value at key 'weight']-->
    (248320, 4096) bfloat16", "dict --[value at key '_parameters']--> dict", "Linear --[attribute
    '_parameters', ...]--> dict". Deleting the name that refers to the model drops the model, and any
    module the library memoised -- the shared embedding is the obvious candidate, at exactly that shape --
    keeps its dictionaries pointing at the weights, and gc cannot free what a live dict points at. That is
    the 1940 MiB that survives two collections, dynamo's reset and the closure undos, and it is the reason
    the release ends up asking for a fresh process image (19 s of respawn on top of the 14 s load).

    The counts are returned, not logged here: "cleared 21 parameters, 3 buffers across 22 modules" is the
    line that tells the next reader the pop ran at all.
    """
    stats = {"parameters": 0, "buffers": 0, "modules": 0}
    stack, seen = [model], set()
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        stats["modules"] += 1
        namespace = getattr(node, "__dict__", None)
        if not isinstance(namespace, dict):
            continue                                        # __slots__-only object: nothing to pop
        for key in ("_parameters", "_buffers"):
            table = namespace.get(key)
            if isinstance(table, dict):
                stats["parameters" if key == "_parameters" else "buffers"] += len(table)
                table.clear()
        children = namespace.get("_modules")
        if isinstance(children, dict):
            stack.extend(list(children.values()))
    return stats


def describe_owner_chain(obj, max_depth: int = 4, exclude=()) -> list:
    """Walk gc referrers upward from obj and say in words who holds it. Returns strings, never objects.

    The release path can already name a survivor by shape -- "release left 1972 MiB live on the device:
    (248320, 4096) bfloat16 1940 MiB in list<-list_iterator,dict" -- and the shape names the owner
    (that one is the lm_head weight, which is why the release has to ask for a fresh process image and
    the next request pays 19 s for it). Naming the OWNER is a different question, and it is the one the
    fix needs, because gc.collect() cannot free what a live dict points at: the release collects twice
    already, so the survivor is strongly reachable and the last long-lived object in the chain has to be
    popped. This is the walk that finds it: the tensor, the list holding it, the iterator over that list,
    and the dict entry, printed with its key.

    Returns rendered lines and keeps no references, so the diagnostic cannot be what keeps the tensor
    alive. Frames and frame locals dicts are skipped: every local in the calling frame is a referrer, and
    a frame is not something a release can pop. The walker's own containers are skipped for the same
    reason -- they are the report's referrer, not the tensor's owner -- and so is `exclude`, the ids the
    caller names: _live_tensors walks gc.get_objects(), and that list refers to every object in the
    process, which is a depth budget spent on the diagnostic instead of on the owner.
    """
    import gc
    import sys
    import types

    frame_locals_ids = set()
    frame = sys._getframe()
    while frame is not None:
        frame_locals_ids.add(id(frame.f_locals))
        frame = frame.f_back

    def is_frame_side(candidate):
        # A frame's locals dict and a frame's args tuple are plain containers that refer to every local
        # in that frame, and they are the noise that drowns the report: every object named in the caller
        # is "held" by them. Their own referrer is the frame, which is the only way to see it from the
        # outside -- and a frame is not something a release can pop, which is the test for what belongs
        # in this report at all.
        if not isinstance(candidate, (dict, tuple)):
            return False
        return any(isinstance(r, types.FrameType) for r in gc.get_referrers(candidate))

    def describe_edge(parent, child):
        if isinstance(parent, dict):
            matches = []
            for key, value in list(parent.items()):
                if value is child:
                    matches.append("value at key %r" % (key,))
                elif key is child:
                    matches.append("dictionary key")
            return ", ".join(matches) or "dict (relationship not identified)"
        if isinstance(parent, list):
            return "list indices %s" % ([i for i, v in enumerate(parent) if v is child][:8],)
        if isinstance(parent, tuple):
            return "tuple indices %s" % ([i for i, v in enumerate(parent) if v is child][:8],)
        if isinstance(parent, types.ModuleType):
            return "module attributes %s" % ([n for n, v in vars(parent).items() if v is child][:8],)
        if type(parent).__name__ == "list_iterator":
            # An iterator does not expose its sequence as an attribute; gc is how it is read. CPython
            # drops the sequence when a built-in list_iterator is truly exhausted, so "sequence
            # reference" here is the report that something stopped mid-traversal -- which is the case
            # this worker is in, and the reason collecting more times does not help.
            return ("list_iterator sequence reference"
                    if any(v is child for v in gc.get_referents(parent))
                    else "list_iterator (sequence not found in referents)")
        return "referrer"

    def attribute_names(parent, child):
        # The edge the release needs. An nn.Module keeps its tensors behind an instance attribute
        # (module.__dict__["_parameters"]["weight"]), so two dict keys name a shape, not a module: the
        # class that has to be popped only shows up when the walk crosses the attribute edge and reads
        # the owning instance. An instance whose __dict__ does not hold the child is not an owner.
        try:
            namespace = vars(parent)
        except TypeError:
            return []
        names = [name for name, value in list(namespace.items()) if value is child]
        if not names and namespace is child:
            # The child IS the instance's own __dict__ (gc reports the instance as its dict's referrer,
            # because the reference is the type's tp_dict pointer, not a value). The names inside it are
            # the instance's attributes, and the one that leads to the tensor is the pop target, so the
            # line reads "ModuleLike --[attribute '_parameters']-->", which is what unload() has to pop.
            names = list(child.keys())
        return names[:8]

    lines = []
    mine = set()                         # containers this walk created: they refer to the report, not to the tensor
    frontier = [(obj, "LEAF")]
    mine.add(id(frontier))
    mine.add(id(frontier[0]))
    seen = {id(obj)}
    for depth in range(max_depth):
        following = []
        mine.add(id(following))
        for child, child_label in frontier:
            parents = gc.get_referrers(child)
            mine.add(id(parents))
            for parent in parents:
                if isinstance(parent, types.FrameType) or id(parent) in mine:
                    continue
                if id(parent) in exclude:
                    # The caller's own snapshot: the list gc.get_objects() returned refers to every object
                    # in the process, so it owns the tensor in exactly the way that tells nobody anything.
                    continue
                if id(parent) in frame_locals_ids or is_frame_side(parent):
                    continue
                kind = type(parent).__name__
                attrs = []
                if (not isinstance(parent, (list, tuple, dict, types.ModuleType))
                        and kind != "list_iterator"):
                    attrs = attribute_names(parent, child)
                    if not attrs:
                        continue
                edge = ("attribute %s" % (", ".join("'%s'" % n for n in attrs),) if attrs
                        else describe_edge(parent, child))
                lines.append("depth=%d: %s id=0x%x --[%s]--> %s"
                             % (depth + 1, kind, id(parent), edge, child_label))
                if id(parent) not in seen:
                    seen.add(id(parent))
                    entry = (parent, "%s@0x%x" % (kind, id(parent)))
                    mine.add(id(entry))
                    following.append(entry)
        frontier = following
        if not frontier:
            break
    return lines


def int8_linear_class():
    """The module class _load_prequantized swaps in, built once torch is in the process.

    A factory and not a class statement at module scope for the same reason the worker imports torch
    lazily: the module must import (and /health must answer) on a machine where the model is not up.
    Built once and kept: a caller that asks twice has to get the same class back, or an isinstance
    check on a loaded module (the test's, and nothing else's) depends on how often it asked.
    """
    global _INT8_LINEAR
    if _INT8_LINEAR is not None:
        return _INT8_LINEAR
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Int8Linear(nn.Module):
        """nn.Linear with int8 weights and a per-output-channel scale, applied to the output.

        The scale is a per-OUTPUT-channel constant, so it factors out of the dot product: sum_j
        (q_ij * s_i) x_j == s_i * sum_j q_ij x_j. Applying it after the matmul is therefore the same
        arithmetic on a vector out_features wide instead of one out_features x in_features wide, which
        is the whole difference in the decode hot path. Dequantizing the weight per call cost 4 bytes
        per parameter of fp32 plus 2 of bf16 written and read back per layer, against the 1 byte per
        parameter the int8 code itself costs: the largest weight in this checkpoint is 12288x4096, so
        one layer paid 192 MiB of fp32 and 96 MiB of bf16 for every token it scored. Measured, that is
        what the rewrite's 112 ms/token is made of (1723 tokens in 193.2 s on the edit request) next to
        the ~5 ms a single read of all the weights takes. The int8 codes are exact in bf16 (|q| <= 127,
        eight mantissa bits cover it), so the cast the matmul gets is lossless.

        The rounding point moves with the scale: the dot product of the exact codes is rounded to bf16
        before s_i multiplies it, where the dequantized-weight form rounded each weight element to bf16
        first. Neither is bounded by the other -- a sum that cancels to near zero loses more here -- so
        the grid bound the swap must respect is the one the test pins, and the scale stays fp32.
        """

        def __init__(self, weight, scale, bias):
            super().__init__()
            self.register_buffer("weight_q8", weight)
            self.register_buffer("weight_scale", scale)
            self.bias = bias

        def forward(self, x):
            out = F.linear(x, self.weight_q8.to(x.dtype))
            out = out.to(torch.float32) * self.weight_scale.t()
            if self.bias is not None:
                out = out + self.bias.to(torch.float32)
            return out.to(x.dtype)

    _INT8_LINEAR = Int8Linear
    return Int8Linear


def _restore_computed_buffers(model, device: str, log):
    """Give back the buffers a module computes in its own __init__, which meta init leaves undefined.

    RoPE is what bites: inv_freq comes from the config's rope_parameters and is in no checkpoint, so the
    assignment pass leaves it an uninitialized meta tensor. Reading one raises, which is the good
    outcome -- the frequencies are the one tensor whose wrong values would not crash a forward, they
    would sample a plausible picture that ignores the prompt's layout. Every such module in this
    checkpoint keeps the arguments its __init__ took on self, so a fresh CPU instance computes the
    tensor and it is copied to the device. Then nothing meta is left: the check is the last thing
    standing between a half-loaded model and a rewrite that answers 200.
    """
    import inspect

    for name, module in model.named_modules():
        signature = None
        for attr, buffer in list(module.named_buffers(recurse=False)):
            if not getattr(buffer, "is_meta", False):
                continue
            if signature is None:
                signature = inspect.signature(type(module).__init__)
            args = []
            for parameter in list(signature.parameters)[1:]:
                if hasattr(module, parameter):
                    args.append(getattr(module, parameter))
                elif signature.parameters[parameter].default is inspect.Parameter.empty:
                    raise RuntimeError("cannot rebuild %s.%s: %s.__init__ needs %s, which the module "
                                       "does not keep on self"
                                       % (name, attr, type(module).__name__, parameter))
                else:
                    break
            fresh = type(module)(*args)                        # on the CPU; these tensors are tiny
            rebuilt = fresh.get_buffer(attr).to(device=device, dtype=buffer.dtype)
            module.register_buffer(attr, rebuilt, persistent=False)
            log.info("pre-quantized: rebuilt %s.%s %s on %s", name, attr, tuple(rebuilt.shape), device)

    for label, items in (("buffer", model.named_buffers()), ("parameter", model.named_parameters())):
        left = [n for n, t in items if getattr(t, "is_meta", False)]
        if left:
            raise RuntimeError("%d %ss are still on meta after the load: %s"
                               % (len(left), label, ", ".join(left[:6])))


def _load_prequantized(model_dir: str, attn: str, log, device: str = "cuda"):
    """Build the enhancer from the directory build_quantized.py wrote; return the CUDA model.

    Why the weights arrive pre-quantized, measured 2026-11-29 on the RTX 5090 with the chat model
    resident: the image interlude's yield leaves at most 18549 MiB of driver-free memory on the card,
    and the BF16 sidecar's weights are 17947 MiB before a single activation -- so no canvas and no
    expert-cache release makes the gate true. Quantizing the language tower's nn.Linear weights to
    int8 (symmetric, per output channel) takes 13196 MiB of those weights down to 6604 MiB and leaves
    lm_head, embed_tokens and the vision tower exact.

    Why the quantizer does not run here: every load-time quantizer measured on this box dies under the
    memory the resident chat model leaves. bitsandbytes' quantize kernel segfaults at sm_120, and
    transformers' own materialize path (core_model_loading._materialize_copy) segfaults inside
    torch.storage.__getitem__ once the host cannot stage the BF16 shards -- which is exactly what
    --expert-ram-mib auto does, it keeps the routed experts in host RAM (3.9 GiB free with serve up).
    build_quantized.py runs where the card AND the host are free. This function only uploads, one
    tensor at a time, so its host cost is the largest single tensor instead of the 17.5 GiB checkpoint,
    and it never asks a quantize kernel to run.
    """
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForImageTextToText

    Int8Linear = int8_linear_class()
    with open(os.path.join(model_dir, MANIFEST_NAME), encoding="utf-8") as handle:
        manifest = json.load(handle)
    layers = list(manifest["int8_layers"])

    # The module tree is built from the config on meta and filled by hand below. from_pretrained is not
    # available for this: transformers 5 refuses a state_dict passed with a model name ("`state_dict`
    # cannot be passed together with a model name"), and the route without one is the materialize path
    # that dies on this box under a host-RAM shortage. meta, not cpu: a CPU init of this config would
    # stage the whole BF16 model in host RAM, which is the exact allocation the resident chat model has
    # no room for. Every tensor is assigned below, so nothing is ever read out of a meta tensor.
    config = AutoConfig.from_pretrained(model_dir)
    cls = AutoModelForImageTextToText._model_mapping[type(config)]
    init = {"dtype": torch.bfloat16}
    if attn:
        init["attn_implementation"] = attn
    with torch.device("meta"):
        model = cls._from_config(config, **init)

    weights = os.path.join(model_dir, manifest["weights_file"])
    uploaded = {}
    with safe_open(weights, framework="pt", device=device) as handle:
        for key in handle.keys():
            uploaded[key] = handle.get_tensor(key)   # one tensor at a time, straight to the card

    plain = {k: v for k, v in uploaded.items() if not k.endswith((".w8", ".ws"))}
    model.load_state_dict(plain, strict=False, assign=True)

    def owner(name):
        parts = name.split(".")
        node = model
        for part in parts[:-1]:
            node = getattr(node, part)
        return node, parts[-1]

    for name in layers:
        parent, attr = owner(name)
        bias = uploaded.get(name + ".bias")
        setattr(parent, attr, Int8Linear(uploaded[name + ".w8"], uploaded[name + ".ws"], bias))
    _restore_computed_buffers(model, device, log)
    log.info("pre-quantized: %d Linear layers int8, %d tensors uploaded, %s from manifest",
             len(layers), len(uploaded), manifest["weights_file"])
    return model


class Enhancer:
    """Holds the checkpoint in GPU memory, or holds nothing at all."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = os.path.abspath(model_dir)
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._system_prompt = None
        self._device = None
        self.loaded_at = 0.0
        # How many rewrites are between "the card is about to be touched" and "generate() returned".
        # generate() runs OUTSIDE self._lock, so the lock is not what keeps unload() away from it -- this
        # count is. A lease measured from activity alone still expires mid-forward on a thinking run
        # longer than the lease, and empty_cache() landing there strands the running job's blocks.
        self._active = 0
        self.weight_bytes = 0
        self._logits_stats = {"wrapped": False, "max_positions": 0, "head_features": 0}
        # The undo of the lm_head patch, kept for unload(): it is what breaks the reference cycle the
        # closure forms with the module it patched. None when there was no head to patch.
        self._undo_logits = None
        # Set by unload() when the release could not return the card, and acted on by watch_parent(): the
        # only proven way back is for this CUDA context to die. See _respawn_needs() below.
        self._respawn = False
        # The listening server, set by serve() right after it binds: the respawn path has to release the
        # port before the successor starts.
        self._httpd = None
        self._load_stats = {"allocated_mib": -1, "reserved_mib": -1, "param_mib": -1,
                            "buffer_mib": -1, "top_buffers": []}

    # -- state ------------------------------------------------------------

    def state(self) -> str:
        return "ready" if self._model is not None else "unloaded"

    def free_mib(self) -> int:
        # Only while torch is actually in this process: importing it builds a CUDA context of a few
        # hundred MiB, and a health check asked from the outside must not be the thing that costs the
        # card that. -1 means "this process holds no device state to report".
        torch = sys.modules.get("torch")
        if torch is None:
            return -1
        try:
            free, _total = torch.cuda.mem_get_info()
            return int(free // (1024 * 1024))
        except Exception:                                    # noqa: BLE001 - diagnostics only
            return -1

    def peak_mib(self) -> int:
        # The largest reservation torch has held since the weights came up -- this rewrite's real cost,
        # which is what kEnhancerReserveBytes must be built from. nvidia-smi sees the same from outside
        # plus the CUDA context and cuBLAS workspaces, which belong to the cost too. -1 = not loaded.
        torch = sys.modules.get("torch")
        if torch is None:
            return -1
        try:
            return int(torch.cuda.max_memory_reserved() // (1024 * 1024))
        except Exception:                                    # noqa: BLE001 - diagnostics only
            return -1

    def reserved_mib(self) -> int:
        # What the card has LOST to this process right now, weights and stranded blocks together. This
        # is the number serve's admission is really competing with, and it is the one that lies by
        # omission if only the peaks are reported: a released checkpoint left 18928 MiB reserved here
        # while /health said unloaded and peak_allocated 18817, which is how a leak in this sidecar
        # looked like a shortage on the card. -1 = no torch in this process yet.
        torch = sys.modules.get("torch")
        if torch is None:
            return -1
        try:
            return int(torch.cuda.memory_reserved() // (1024 * 1024))
        except Exception:                                    # noqa: BLE001 - diagnostics only
            return -1

    def allocated_mib(self) -> int:
        # What is live this instant. reserved_mib - allocated_mib is the stranded part a release owes
        # the card. -1 = no torch in this process yet.
        torch = sys.modules.get("torch")
        if torch is None:
            return -1
        try:
            return int(torch.cuda.memory_allocated() // (1024 * 1024))
        except Exception:                                    # noqa: BLE001 - diagnostics only
            return -1

    def _live_tensors(self, torch, limit: int = 6) -> str:
        # Name the survivors instead of counting them. The shape says which subsystem owns the bytes and
        # gc.get_referrers says which object still points at them, which is the difference between one
        # targeted cleanup and a guess. Runs only on the branch where a release already failed, so the
        # walk over every object in the process is affordable there and nowhere else.
        described = []
        own = "frame:_live_tensors"

        def notable(ref):
            label = _referrer_name(ref)
            return label if label not in ("dict", "list", "tuple", "set") and own not in label else None
        saved = list(warnings.filters)
        warnings.simplefilter("ignore")           # touching torch's enum aliases warns once per object
        try:
            # Describe each tensor as it is walked and keep only strings: a list of the tensors would
            # itself become a referrer of everything it reports, and the first version of this printed
            # "list" as the owner of its own measurement.
            snapshot = gc.get_objects()
            for obj in snapshot:
                try:
                    if not isinstance(obj, torch.Tensor) or not obj.is_cuda:
                        continue
                    size = obj.numel() * obj.element_size()
                    if size < 64 * 2**20:
                        continue
                    if os.environ.get("PE_LEAK_DIAG"):
                        # The shape names the owner; the chain names the entry to pop. Off by default
                        # because a referrer walk of a process holding 11 GiB of tensors is not free --
                        # it runs on the branch where the release already failed, and only when asked.
                        for line in describe_owner_chain(obj,
                                                          max_depth=int(os.environ["PE_LEAK_DIAG"]),
                                                          exclude=(id(snapshot),)):
                            log.warning("leak chain %s %s: %s", tuple(obj.shape), obj.dtype, line)
                    owners = []
                    for ref in gc.get_referrers(obj)[:4]:
                        label = _referrer_name(ref)
                        if label in ("dict", "list", "tuple", "set"):
                            # A bare "list" names nobody: one more level says which real object owns that
                            # container, which is what separates a library cache from this file's own bug.
                            parents = sorted({name for name in (notable(parent)
                                                                for parent in gc.get_referrers(ref)[:4])
                                              if name})
                            if parents:
                                label += "<-" + ",".join(parents)
                        owners.append(label)
                except Exception:                                # noqa: BLE001 - one bad object, not the run
                    continue
                described.append((size, "%s %s %d MiB%s" % (
                    tuple(obj.shape), str(obj.dtype).replace("torch.", ""), size // 2**20,
                    " in " + ",".join(owners) if owners else "")))
        except Exception:                                        # noqa: BLE001 - diagnostics only
            return "<unavailable>"
        finally:
            warnings.filters = saved
        described.sort(key=lambda item: -item[0])
        return "; ".join(text for _, text in described[:limit]) if described else "<no cuda tensors>"

    # -- lifecycle --------------------------------------------------------

    def load(self) -> dict:
        with self._lock:
            if self._model is not None:
                return {"ok": True, "loaded": True, "weight_bytes": self.weight_bytes,
                        "resident": self._load_stats, "already": True}
            config = os.path.join(self.model_dir, "config.json")
            if not os.path.isfile(config):
                raise FileNotFoundError("no config.json in " + self.model_dir)
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            started = time.time()
            log.info("loading %s", self.model_dir)
            attn = os.environ.get("PE_ATTN_IMPLEMENTATION", "").strip()
            # The card never holds the resident LLM, this sidecar and the DiT at once, and the
            # RTX 5090 cannot fit the BF16 sidecar beside the resident chat model: the 17947 MiB of
            # BF16 weights alone put the gate floor (17947 + 512 margin + 256 headroom = 18715)
            # above the 18549 MiB the card has free at the yield (measured 2026-11-29, chat resident:
            # the interlude unmaps 17984 MiB of expert cache and KV and lands there), so /load OOMs
            # before the 18840 MiB rewrite peak is ever reached. The expert-cache interlude is fully
            # spent, so weight bytes are the only lever left, and they are why a directory carrying
            # quant_manifest.json (build_quantized.py) loads instead: int8 language-tower weights bring
            # the resident set to 11356 MiB, which the yield does cover. lm_head, embed_tokens and the
            # vision tower stay BF16, so the 248320-wide sampling logits stay exact.
            if os.path.isfile(os.path.join(self.model_dir, MANIFEST_NAME)):
                log.info("loading pre-quantized %s", self.model_dir)
                model = _load_prequantized(self.model_dir, attn, log)
            else:
                load_kwargs = {"dtype": torch.bfloat16, "device_map": "cuda:0"}
                # Everything in this process that is not the weights measured 5.7 GiB of peak
                # (_p10_squeeze.json: 23659 MiB on a 666 MiB idle card, 17964 MiB of it the safetensors).
                # That turned out to be the eight full-attention layers falling through to the math
                # backend -- fp32 score blocks of 5118*5118*16*4 = 1600 MiB each -- which is what
                # _fused_full_attention around generate() exists to prevent; the same job now costs
                # 19564 MiB (_p10_resident.json). Which kernel from_pretrained settles on is not visible
                # from the outside, so the environment still names it when asked to.
                if attn:
                    load_kwargs["attn_implementation"] = attn
                model = _from_pretrained(AutoModelForImageTextToText, self.model_dir, load_kwargs)
            model.eval()
            self._logits_stats, self._undo_logits = _single_position_logits(model)
            processor = AutoProcessor.from_pretrained(self.model_dir)
            weight_bytes = sum(
                p.numel() * p.element_size() for p in model.parameters())
            self._model, self._processor = model, processor
            self._device = str(next(model.parameters()).device)
            self.weight_bytes = weight_bytes
            self.loaded_at = time.time()
            # What is actually resident before anything runs, so that a gap above the weights can be
            # attributed. It answered the question it was written for: buffer_mib came back 0, which
            # ruled out a lazily built position or rope table (a BUFFER, invisible to a sum over
            # parameters) and left an activation peak -- the attention kernel -- as the only owner of
            # the 4.5 GiB. Kept because it is the measurement that separates "chase the kernel" from
            # "shrink the loaded model", and it has to happen before the counters are reset.
            buffers = [(name, int(tensor.numel()) * int(tensor.element_size()))
                       for name, tensor in model.named_buffers()]
            buffers.sort(key=lambda item: -item[1])
            self._load_stats = {
                "allocated_mib": int(torch.cuda.memory_allocated() // (1024 * 1024)),
                "reserved_mib": int(torch.cuda.memory_reserved() // (1024 * 1024)),
                "param_mib": int(weight_bytes // (1024 * 1024)),
                "buffer_mib": int(sum(size for _, size in buffers) // (1024 * 1024)),
                "top_buffers": [[name, size // (1024 * 1024)] for name, size in buffers[:6]],
            }
            # The load's own scratch (the safetensors staging, the first dispatch) is not something a
            # rewrite needs; hand it back and start the peak count here, so the peak /health reports is
            # the reservation of ONE real rewrite on top of the weights.
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            # The text stack and the vision stack choose separately; both are reported so a
            # measurement run can tell which kernel the peak was actually produced under.
            kernels = [getattr(getattr(model, "config", None), "_attn_implementation", None),
                       getattr(getattr(model.config, "vision_config", None),
                               "_attn_implementation", None)]
            log.info("loaded in %.1fs, %.2f GiB on %s, attn %s, logits %s, resident %s, "
                     "free now %d MiB",
                     time.time() - started, weight_bytes / 2**30, self._device,
                     kernels, self._logits_stats, self._load_stats, self.free_mib())
            return {"ok": True, "loaded": True, "weight_bytes": weight_bytes,
                    "seconds": time.time() - started, "device": self._device,
                    "attn": kernels, "logits": self._logits_stats,
                    "resident": self._load_stats,
                    "reserved_mib": self.peak_mib()}

    def unload(self) -> dict:
        with self._lock:
            if self._active:
                # A rewrite is inside generate() right now. Releasing the cache there does not kill the
                # running tensors -- it strands them and makes the next allocation pay for it, on a job
                # the client is still waiting for. So the release waits for the work instead: the idle
                # timer asks again in five seconds, and serve's own /unload at the end of the batch gets
                # there as soon as nothing is in flight. ok stays true because nothing went wrong.
                return {"ok": True, "loaded": True, "freed_mib": 0,
                        "deferred": "%d rewrite(s) in flight" % self._active}
            torch = sys.modules.get("torch")
            if torch is None:
                # Nothing was ever loaded, so there is no CUDA context here to hand back either --
                # importing torch to find that out would cost the card a context of its own.
                return {"ok": True, "loaded": False, "freed_mib": 0, "reserved_mib": -1,
                        "allocated_mib": -1, "was_loaded": False}
            before = self.free_mib()
            was_loaded = self._model is not None
            # The number serve's admission gate (kEnhancerReserveBytes) is actually made of, taken by the
            # only process that can know it: the peak since load()'s reset_peak_memory_stats(), so the
            # reservation of ONE real rewrite on top of the weights, on the path the worker really uses.
            # /health answers it too, but only until serve's /unload -- and the release below respawns
            # the process, after which the counter is gone; the launcher starts this worker with a console
            # nobody reads. So it is written down here, at the moment of the release, on every run.
            peak_reserved, peak_allocated = self.peak_mib(), self.peak_allocated_mib()

            model, processor = self._model, self._processor
            self._model, self._processor, self._system_prompt = None, None, None
            if model is not None:
                # Empty the dictionaries the weights live in while this function still holds the graph --
                # see release_parameters. The name del below cannot reach a module the library memoised,
                # and a live dict entry is what every later collect() steps over.
                cleared = release_parameters(model)
                log.info("release cleared %d parameters and %d buffers across %d modules",
                         cleared["parameters"], cleared["buffers"], cleared["modules"])
            undo, self._undo_logits = self._undo_logits, None
            if undo is not None:
                undo()                       # drop the lm_head closure before anything is collected
            del model, processor
            # The compile caches hold parameters by their own keys, so deleting the model does not reach
            # them: after every cleanup above the release still reported the 248320 x 4096 lm_head weight
            # -- 1940 MiB -- alive, referenced from a list and a dict rather than from anything this file
            # created, and a live block cannot be cudaFree'd. torch._dynamo.reset() is the documented way
            # to drop those caches; it runs before the collection below so the tensors it releases are
            # gone by the time empty_cache() looks for unused segments.
            reset = getattr(getattr(torch, "_dynamo", None), "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:                            # noqa: BLE001 - reported by the check below
                    log.warning("torch._dynamo.reset() failed")
            self._logits_stats = {"wrapped": False, "max_positions": 0, "head_features": 0}
            self._load_stats = {"allocated_mib": -1, "reserved_mib": -1, "param_mib": -1,
                                "buffer_mib": -1, "top_buffers": []}
            # empty_cache() only hands back blocks that NOTHING points at, and a monkeypatched forward
            # is a cycle: the instance attribute held the closure, the closure held the bound original,
            # the bound original held the module carrying 17.5 GiB of weights. Without a collection the
            # weights stay live through the release and the cache has nothing to return -- measured as
            # /unload answering ok with loaded false while this process still reserved 18928 MiB and the
            # card had 410 MiB free, which every later image job paid for as a 503
            # image_vram_insufficient. So: break the patches, collect, then release. And do it even when
            # the weights are already gone -- a reservation stranded by an earlier release is exactly
            # what this has to reclaim, which is why the "already unloaded" branch no longer returns
            # before the release.
            for _attempt in range(RELEASE_TRIES):
                # Twice, not once. The last thing standing between this release and an empty card was a
                # suspended generator -- the survivors were a 248320 x 4096 tensor referenced from a list
                # held by a list_iterator and a dict, and CPython frees such a cycle only on the pass
                # AFTER the one that finds it. That is also why a SECOND /unload, minutes later, took
                # every byte back (reserved 17978 -> 32) with nothing else having changed: an ordinary
                # collection had run in between. So the release that serve makes once has to do both
                # passes itself instead of leaving the card to chance.
                gc.collect()
                gc.collect()
                try:
                    torch.cuda.synchronize()
                except Exception:                            # noqa: BLE001 - a dead context cannot hold
                    pass                                      # blocks this call is trying to return
                torch.cuda.empty_cache()
                if self.reserved_mib() <= RELEASE_FLOOR_MIB:
                    break
                # Not yet: the blocks this process handed back are still waiting on the device to retire
                # the work that used them. Ask again shortly instead of handing serve an "ok" that left
                # the card spoken for.
                time.sleep(RELEASE_SETTLE_SEC)
            if self.reserved_mib() > RELEASE_FLOOR_MIB:
                # Nothing in this process can be trusted to hand those segments back: gc (twice), the
                # monkeypatch undos, the weakref head and torch._dynamo.reset() were each measured and
                # each left the same 17978 MiB reserved, with the survivors named down to the tensor --
                # one 248320 x 4096 lm_head weight pinned by a third party's live list_iterator. A fresh
                # process image is the release that cannot fail, so ask for one; watch_parent() carries
                # it out once the answer that asked for it has been sent.
                self._respawn = True
            if self.allocated_mib() > RELEASE_FLOOR_MIB:
                # Still live, so no cudaFree can touch those segments and the card stays spoken for. Say
                # WHAT is holding it -- the shape names the owner, which is the difference between one
                # targeted cleanup and a guess: a [1,kv_heads,seq,head_dim] family is the generate() KV
                # cache the library keeps on the module, [1,3,H,W] is a processor output, [1,heads,seq,seq]
                # is a materialised attention score. Measured here as 1972 MiB surviving the release.
                log.warning("release left %d MiB live on the device: %s",
                            self.allocated_mib(), self._live_tensors(torch))
            freed = self.free_mib() - before
            reserved = self.reserved_mib()
            allocated = self.allocated_mib()
            log.info("released %s: free %d -> %d MiB, reserved %d MiB, allocated %d MiB, "
                     "peak since the last load %d MiB reserved / %d MiB allocated",
                     "the weights" if was_loaded else "a stranded reservation",
                     before, before + freed, reserved, allocated, peak_reserved, peak_allocated)
            return {"ok": True, "loaded": False, "was_loaded": was_loaded, "freed_mib": freed,
                    "reserved_mib": reserved, "allocated_mib": allocated}

    # -- the one thing it is for -----------------------------------------

    def system_prompt(self) -> str:
        if self._system_prompt is None:
            path = os.path.join(self.model_dir, "system_prompt.txt")
            with open(path, "r", encoding="utf-8") as handle:
                self._system_prompt = handle.read().strip()
            if not self._system_prompt:
                raise RuntimeError("system_prompt.txt is empty in " + self.model_dir)
        return self._system_prompt

    def peak_allocated_mib(self) -> int:
        # Reserved is what the card lost; allocated is what was really needed. The gap is stranded
        # blocks, and only a gap worth closing is worth an allocator flag -- so the two are reported
        # side by side rather than one of them being trusted. -1 = not loaded.
        torch = sys.modules.get("torch")
        if torch is None:
            return -1
        try:
            return int(torch.cuda.max_memory_allocated() // (1024 * 1024))
        except Exception:                                    # noqa: BLE001 - diagnostics only
            return -1

    def rewrite(self, prompt: str, images: list, seed: int,
                max_pixels: int = MAX_IMAGE_PIXELS,
                logits_to_keep_last: bool = True) -> dict:
        # The request's own shape is checked first, whether or not the weights are up: a client that
        # sent no pictures or an empty instruction is wrong in the same way at any time, and answering
        # it with "not loaded" would make a 400 depend on the lease.
        if not prompt.strip():
            raise ValueError("prompt is empty")
        if not images:
            raise ValueError("the edit task needs at least one source image")
        if len(images) > MAX_IMAGES:
            raise ValueError("too many images (the edit task addresses <image1>..)")
        pictures = [_decode_image(item, max_pixels) for item in images]

        import torch

        # Where the 4498 MiB above the weights comes from (_p10_resident.json: allocated at load is
        # exactly the parameter sum, every buffer is 0 MiB, so the rewrite itself creates the peak --
        # and 1830 MiB of it is what the interlude gate is short by). The allocator's history names
        # the Python line behind every block, which is the only way to tell a chunked prefill from a
        # KV cache from an over-eager vision tower without guessing. Gated by an environment
        # variable so a measurement run costs the production path nothing.
        snapshot = (os.environ.get("PE_MEM_SNAPSHOT") or "").strip()
        if snapshot:
            try:
                torch.cuda.memory._record_memory_history(
                    max_entries=int(os.environ.get("PE_MEM_HISTORY_ENTRIES", "60000")))
            except Exception as exc:                            # noqa: BLE001 - diagnostics only
                log.info("memory history unavailable: %s", exc)
                snapshot = ""

        with self._lock:
            if self._model is None:
                raise RuntimeError("the enhancer is not loaded; POST /load first")
            model, processor = self._model, self._processor

        # The idle lease measures from here, not from /load. This is a 9B model thinking with
        # max_new_tokens 24000, and a second rewrite inside the same batch would otherwise run under a
        # lease that started counting at load time and could expire while generate() still holds the card.
        self.loaded_at = time.time()

        # Images first, in the order given, because the shipped system prompt tells the model to
        # address them as <image1>, <image2>, ... in that order; reordering silently re-points
        # every reference in the rewrite (refs/q21_prompt_rewrite_README.md:66-73).
        content = [{"type": "image", "image": picture} for picture in pictures]
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": content},
        ]

        started = time.time()
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        inputs = processor(images=pictures, text=[text], return_tensors="pt").to(
            model.device, torch.bfloat16)
        torch.manual_seed(seed)
        sampling = edit_sampling()
        kwargs = dict(sampling)
        kwargs["eos_token_id"] = _stop_token_ids(processor)
        if logits_to_keep_last:
            # The whole prompt goes through lm_head otherwise: this vocabulary is 248320 rows wide,
            # so a two-thousand-token prefill materialises about 1.2 GiB of logits that generate()
            # only ever reads the last row of. Keeping one logit is the same answer without that
            # tensor -- and this process shares the card with the DiT, so a gigabyte is a real term
            # in whether an edit request fits at all.
            kwargs["logits_to_keep"] = 1
        undo_attention = _fused_full_attention(torch)
        # The window unload() must not land in starts here, at the touch of the card, and ends when
        # generate() returns -- which for a thinking run can be longer than the idle lease.
        with self._lock:
            self._active += 1
        try:
            with torch.inference_mode():
                try:
                    out = model.generate(**inputs, **kwargs)
                except TypeError as exc:
                    if "logits_to_keep" not in str(exc):
                        raise
                    # A transformers old enough not to know the argument: it is an optimisation, not
                    # the task, so pay the logits rather than refuse the edit.
                    log.info("this transformers has no logits_to_keep; generating with full logits")
                    kwargs.pop("logits_to_keep", None)
                    out = model.generate(**inputs, **kwargs)
        finally:
            undo_attention()
            with self._lock:
                self._active -= 1
            # Quiet time counts from when the work ENDED, so an idle worker gives the weights back
            # idle_unload_sec after its last rewrite instead of after its first.
            self.loaded_at = time.time()
        generated = out[0][inputs["input_ids"].shape[1]:]
        answer = processor.tokenizer.decode(generated, skip_special_tokens=False)
        thinking, body = _split_thinking(answer)
        parsed = _parse_answer(body)
        if snapshot:
            # Written after the decode so the snapshot covers the whole generate() and nothing of the
            # answer handling. Recording stays off unless PE_MEM_SNAPSHOT named a path, so this is
            # invisible to a normal request.
            try:
                torch.cuda.memory._dump_snapshot(snapshot)
                log.info("memory history written to %s", snapshot)
            except Exception as exc:                            # noqa: BLE001 - diagnostics only
                log.info("memory snapshot failed: %s", exc)
            finally:
                try:
                    torch.cuda.memory._record_memory_history(enabled=None)
                except Exception:                               # noqa: BLE001 - diagnostics only
                    pass
        # head_features, not vocab: _single_position_logits records the width the head is handed
        # (hidden_size), which is the fact that proves whether the slice was reached. Reading a key
        # it no longer returns raised KeyError after generate() and threw the finished rewrite away.
        log.info("rewrote in %.1fs (%d new tokens, parse_ok=%s), head saw %d positions of %d features",
                 time.time() - started, generated.shape[0], parsed["parse_ok"],
                 self._logits_stats["max_positions"], self._logits_stats["head_features"])
        return {
            "ok": True,
            "loaded": True,
            "logits": dict(self._logits_stats),
            "rewritten_prompt": parsed["rewritten_prompt"],
            "wh_ratio": parsed["wh_ratio"],
            "ratio_follow": parsed["ratio_follow"],
            "thinking": thinking,
            "parse_ok": parsed["parse_ok"],
            "seconds": time.time() - started,
            "new_tokens": int(generated.shape[0]),
            "image_sizes": [[p.width, p.height] for p in pictures],
            "sampling": dict(sampling),
        }


def _decode_image(payload: str, max_pixels: int = MAX_IMAGE_PIXELS):
    from PIL import Image

    if isinstance(payload, str) and payload.startswith("data:"):
        payload = payload.split(",", 1)[-1]
    if len(payload) > 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 8:
        raise ValueError("an image exceeds the accepted budget")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("an image is not valid base64") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("an image exceeds the accepted budget")
    picture = Image.open(io.BytesIO(raw))
    if max_pixels and picture.width * picture.height > max_pixels:
        # Downscale to the budget, then to a whole number of 32-pixel patches (patch 16 x merge 2),
        # so the processor's own smart-resize has nothing left to round and cannot push the token
        # count back up. LANCZOS because this picture is the only thing the rewriter sees of the
        # user's edit subject.
        scale = (float(max_pixels) / float(picture.width * picture.height)) ** 0.5
        width = max(32, int(picture.width * scale) // 32 * 32)
        height = max(32, int(picture.height * scale) // 32 * 32)
        picture = picture.resize((width, height), Image.LANCZOS)
    picture.load()
    if picture.mode != "RGB":
        picture = picture.convert("RGB")
    return picture


def _split_thinking(answer: str) -> tuple:
    """The checkpoints emit a think block before the answer JSON (thinking is required).

    Thinking is required by the checkpoint, so a think block is expected before the JSON.
    A missing close marker costs only the thinking field -- the whole text is then treated
    as the answer and the parser still gets its chance, which is what the release's own
    runners do (parse_ok=false with the raw text kept, never a silent drop).
    """
    if "</think>" in answer:
        head, _, tail = answer.partition("</think>")
        head = head.split("<think>", 1)[-1]
        return head.strip(), tail.strip()
    return "", answer.strip()


def _parse_answer(body: str) -> dict:
    """Strict on the contract, tolerant about the wrapping.

    The answer must be the three shipped fields (refs/q21_system_prompt_edit.txt:175-183).
    Anything that does not parse is reported as parse_ok=false with the raw text kept,
    exactly as the release's own runners do -- a rejected answer is visible, never silent.
    """
    empty = {"rewritten_prompt": "", "wh_ratio": "", "ratio_follow": "", "parse_ok": False}
    text = body.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, finish = text.find("{"), text.rfind("}")
    if start < 0 or finish <= start:
        return empty
    try:
        record = json.loads(text[start:finish + 1])
    except json.JSONDecodeError:
        return empty
    if not isinstance(record, dict) or set(record) != set(EDIT_FIELDS):
        return empty
    out = {}
    for field in EDIT_FIELDS:
        value = record[field]
        if not isinstance(value, str):
            return empty
        out[field] = value.strip()
    out["parse_ok"] = bool(out["rewritten_prompt"])
    if not out["parse_ok"]:
        return empty
    return out


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "InfernixPE/1"
    enhancer: Enhancer  # set on the class by serve()
    timeout_guard = None

    def log_message(self, fmt, *args):  # route the access log through logging
        log.info("%s %s", self.address_string(), fmt % args)

    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > (MAX_IMAGE_BYTES * (MAX_IMAGES + 1) * 4) // 3 + 4096:
            raise ValueError("the request body is too large")
        try:
            record = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("the request body is not JSON") from exc
        if not isinstance(record, dict):
            raise ValueError("the request body is not a JSON object")
        return record

    def do_GET(self) -> None:                                  # noqa: N802 - httplib spelling
        if self.path != "/health":
            self._send(404, {"ok": False, "error": "unknown path"})
            return
        self._send(200, {"ok": True, "state": self.enhancer.state(),
                         "model_dir": self.enhancer.model_dir,
                         "loaded": self.enhancer.state() == "ready",
                         "weight_bytes": self.enhancer.weight_bytes,
                         "device": self.enhancer._device,
                         "free_mib": self.enhancer.free_mib(),
                         # What this process costs the card RIGHT NOW, not what it once cost: the peaks
                         # below are history, and a worker that leaked its reservation read unloaded
                         # beside a peak that said nothing was wrong.
                         "reserved_mib": self.enhancer.reserved_mib(),
                         "allocated_mib": self.enhancer.allocated_mib(),
                         "peak_reserved_mib": self.enhancer.peak_mib(),
                         "peak_allocated_mib": self.enhancer.peak_allocated_mib(),
                         "max_image_pixels": MAX_IMAGE_PIXELS,
                         "sampling": edit_sampling()})

    def do_POST(self) -> None:                                 # noqa: N802 - httplib spelling
        try:
            body = self._body()
            if self.path == "/load":
                self._send(200, self.enhancer.load())
            elif self.path == "/unload":
                self._send(200, self.enhancer.unload())
            elif self.path == "/rewrite":
                prompt = body.get("prompt", "")
                images = body.get("images", [])
                if not isinstance(prompt, str) or len(prompt) > MAX_PROMPT_CHARS:
                    raise ValueError("prompt must be a string under %d characters"
                                     % MAX_PROMPT_CHARS)
                if not isinstance(images, list) or not all(isinstance(i, str) for i in images):
                    raise ValueError("images must be a list of base64 strings")
                seed = body.get("seed", 42)
                if not isinstance(seed, int):
                    raise ValueError("seed must be an integer")
                # Both are measurement and escape hatches, not client API: serve never sends them, and
                # each is checked so a stray value cannot become an unbounded one.
                max_pixels = body.get("max_image_pixels", MAX_IMAGE_PIXELS)
                if not isinstance(max_pixels, int) or max_pixels < 0:
                    raise ValueError("max_image_pixels must be a non-negative integer")
                keep_last = body.get("logits_to_keep_last", True)
                if not isinstance(keep_last, bool):
                    raise ValueError("logits_to_keep_last must be a boolean")
                self._send(200, self.enhancer.rewrite(prompt, images, seed,
                                                     max_pixels=max_pixels,
                                                     logits_to_keep_last=keep_last))
            else:
                self._send(404, {"ok": False, "error": "unknown path"})
        except ValueError as exc:
            self._send(400, {"ok": False, "error": str(exc), "code": "pe_bad_request"})
        except FileNotFoundError as exc:
            self._send(500, {"ok": False, "error": str(exc), "code": "pe_model_missing"})
        except Exception as exc:                                # noqa: BLE001 - the wire must not die
            log.exception("request failed")
            self._send(500, {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
                             "code": "pe_internal"})


def idle_due(loaded_at: float, idle_unload_sec: int, now: float) -> bool:
    """The idle-lease rule, on its own, so a probe can hold it to a number without a model or a card.

    It measures from the LAST ACTIVITY, which is what Enhancer.rewrite stamps, not from the load: a
    lease measured from /load alone expires whatever the worker is doing, and the timer thread would
    then run unload() -- including torch.cuda.empty_cache() -- while another thread sits inside
    generate(). The launcher runs this worker with --idle-unload-sec 180 (STATE 2026-11-01), and a
    whole enhanced request measured 190.9 s (STATE:4522), so that window is not hypothetical.
    """
    return idle_unload_sec > 0 and now - loaded_at > idle_unload_sec


def watch_parent(parent_pid: int, idle_unload_sec: int, enhancer: Enhancer) -> None:
    """Exit when serve dies, and release the weights when a batch goes quiet.

    The idle timer is the second half of the lease: serve says /unload when it ends a
    batch, and if it never gets the chance (a client vanished mid-job) the weights go
    back on their own so the resident LLM is not starved by an orphaned worker. "Quiet"
    means no rewrite for idle_unload_sec -- not "the load is that old", which would pull
    the weights out from under a rewrite in flight.
    """
    while True:
        time.sleep(5.0)
        if parent_pid > 0:
            try:
                os.kill(parent_pid, 0)
            except OSError:
                log.info("parent pid %d is gone; exiting", parent_pid)
                os._exit(0)
        if enhancer.state() == "ready" and idle_due(enhancer.loaded_at, idle_unload_sec,
                                                     time.time()):
            log.info("idle past %ds; unloading", idle_unload_sec)
            enhancer.unload()
        if enhancer._respawn and enhancer.state() != "ready" and enhancer._active == 0:
            # Replace this process image: every byte of CUDA memory the driver still attributes to it
            # goes with the CUDA context, which is what serve's next image job needs and what no
            # in-process release managed. The listening socket is Python-owned and closed by exec, so the
            # new image binds the same port. A request that finds nobody home for a couple of seconds is
            # the documented skip for prompt_enhance auto, never a refused picture.
            log.info("respawning to reclaim the %d MiB the release could not return",
                     enhancer.reserved_mib())
            enhancer._respawn = False
            time.sleep(1.0)                                   # let the /unload answer that asked drain
            try:
                # Close the listening socket FIRST: a successor that finds the port taken prints
                # "another prompt enhancer already answers" and leaves, which would leave the card with
                # nobody able to give it back. Then spawn with a list, not os.execv -- Windows execv
                # re-quotes the command line and split this project's own path at its space
                # ("can't open file 'C:\\Users\\Micke\\Documents\\Kodprojekt\\Infernix'"), so the worker
                # died instead of restarting. A new console keeps it visible to the operator, and the
                # exiting process closes the window it came from.
                if enhancer._httpd is not None:
                    try:
                        enhancer._httpd.server_close()
                    except Exception:                          # noqa: BLE001 - best effort before exiting
                        pass
                subprocess.Popen([sys.executable, "-I"] + sys.argv, close_fds=True,
                                 creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            except OSError as exc:
                log.error("respawn failed (%s); exiting so the launcher can restart it", exc)
            os._exit(0)


def _answers_as_worker(port: int) -> bool:
    """True when something on this port already answers like this program does."""
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2) as reply:
            record = json.loads(reply.read().decode("utf-8"))
    except Exception:                                        # noqa: BLE001 - a probe, not a request
        return False
    return bool(record.get("ok")) and "state" in record and "weight_bytes" in record


def serve(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True,
                        help="the PE-I2I checkpoint directory (config.json, system_prompt.txt)")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--parent-pid", type=int, default=0,
                        help="exit when this pid is gone (serve passes its own)")
    parser.add_argument("--idle-unload-sec", type=int, default=180)
    parser.add_argument("--once", action="store_true",
                        help="load, rewrite one request from --input, print it, exit (smoke test)")
    parser.add_argument("--input", default="", help="one JSONL line for --once")
    parser.add_argument("--log-file", default="",
                        help="also append the log to this file. The release is the measurement the "
                             "enhancer gate is made of, and watch_parent()'s respawn gives the "
                             "successor a NEW console (CREATE_NEW_CONSOLE), so a worker restarted that "
                             "way otherwise loses every line after the respawn -- which is where the "
                             "numbers are. The file outlives the process image, and the respawned child "
                             "reopens it by path because the flag rides in sys.argv.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s PE %(levelname)s %(message)s")
    if args.log_file:
        try:
            # Append, and flush per record: a process that dies the way this one does (os._exit after a
            # respawn) does not get to flush a buffer, and the lines it died holding are the evidence.
            handle = logging.FileHandler(args.log_file, mode="a", encoding="utf-8")
            handle.setFormatter(logging.Formatter("%(asctime)s PE %(levelname)s %(message)s"))
            logging.getLogger().addHandler(handle)
            log.info("logging to %s as well", args.log_file)
        except OSError as exc:
            log.error("--log-file %s cannot be opened (%s); continuing on stderr", args.log_file, exc)
    enhancer = Enhancer(args.model_dir)

    if args.once:
        line = args.input or sys.stdin.readline()
        record = json.loads(line)
        enhancer.load()
        print(json.dumps(enhancer.rewrite(record.get("prompt", ""),
                                          record.get("input_images", []) and
                                          [_read_file(p) for p in record["input_images"]],
                                          int(record.get("seed", 42))), ensure_ascii=False))
        return 0

    Handler.enhancer = enhancer
    try:
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        # The ordinary case after a redeploy: the worker the last launcher started is still holding the
        # port. When the thing answering there is a worker of this kind, leave it the port and say so --
        # a traceback in the new window teaches nothing, and two processes cannot share 20 GB anyway.
        if not _answers_as_worker(args.port):
            log.error("cannot listen on 127.0.0.1:%d: %s", args.port, exc)
            return 1
        log.info("another prompt enhancer already answers on port %d; leaving it the port",
                 args.port)
        return 0
    enhancer._httpd = httpd
    threading.Thread(target=watch_parent, args=(args.parent_pid, args.idle_unload_sec, enhancer),
                     daemon=True).start()
    log.info("listening on 127.0.0.1:%d for %s (state %s)", args.port, enhancer.model_dir,
             enhancer.state())
    httpd.serve_forever()
    return 0


def _read_file(path: str) -> str:
    with open(path, "rb") as handle:
        return base64.b64encode(handle.read()).decode("ascii")


if __name__ == "__main__":
    sys.exit(serve(sys.argv[1:]))
