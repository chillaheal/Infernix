"""Build the pre-quantized prompt-enhancer checkpoint: int8 language tower, everything else exact.

WHY THIS EXISTS. serve promises the card to this sidecar before it loads it
(src/serve/image_generation_service.cpp, kEnhancerReserveBytes), and the BF16 checkpoint cannot meet
any promise the RTX 5090 can keep beside the resident chat model: the image interlude's yield leaves
18549 MiB of driver-free memory (it unmaps 17984 MiB and lands there, measured 2026-11-29), while the
BF16 weights alone are 17947 MiB and one rewrite peaks at 18840 MiB. Quantizing the language tower's
nn.Linear weights to symmetric per-output-channel int8 leaves lm_head (1940 MiB), embed_tokens
(1940 MiB) and the vision tower (870 MiB) bit-exact and takes 13196 MiB of Linear weights to 6604 MiB,
which the yield does cover.

WHY THE QUANTIZER RUNS HERE AND NOT IN THE WORKER. Every load-time quantizer measured on this box with
serve resident dies: bitsandbytes' kernel segfaults at sm_120, and transformers' own
core_model_loading._materialize_copy segfaults in torch.storage.__getitem__ once the host has no room
to stage the BF16 shards -- and the chat model keeps its routed experts in host RAM
(--expert-ram-mib auto), leaving ~3.9 GiB. So the quantizer runs once, where the card AND the host are
free, and the worker only uploads int8 tensors one at a time (pe_worker._load_prequantized).

RUN ME WHEN NOTHING ELSE IS ON THE MACHINE: stop serve (the launcher's window) and close anything
else that touches the card, then

    python -I tools/prompt_enhancer/build_quantized.py ^
        "..\\Infernix-data\\Qwen-Image-2.1-PE-I2I" ^
        "..\\Infernix-data\\Qwen-Image-2.1-PE-I2I-INT8"

The last lines are the numbers that go into kEnhancerReserveBytes: the resident set the load needs and
the peak one rewrite reaches. The build finishes by loading the directory it just wrote through the
runtime path, so what it prints is measured, not calculated -- and it is measured in a process that
held the source, so confirm it against the live sidecar's GET /health (peak_reserved_mib after one
/rewrite), which never did. A number that disagrees with the size of the checkpoint is a reference the
converter still holds, not a bigger model.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pe_worker                                              # noqa: E402  (module-level: no torch)

# Kept exact, in MiB: the sampling logits (248320-wide) and the input embedding dominate a rewrite's
# numerical quality per byte, and the vision tower decides what the enhancer sees at all. All three
# are small next to the 13 GiB of language-tower Linears that int8 does take.
KEEP_EXACT = ("lm_head", "embed_tokens", "visual", "rotary_emb")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", help="the BF16 checkpoint directory (has config.json)")
    ap.add_argument("target", help="the pre-quantized directory to write")
    ap.add_argument("--rewrite-check", action="store_true",
                    help="also run one rewrite against PROBE_REF (needs the free card) and report its peak")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText

    src = os.path.abspath(args.source)
    dst = os.path.abspath(args.target)
    if not os.path.isfile(os.path.join(src, "config.json")):
        raise SystemExit("no config.json in " + src)
    os.makedirs(dst, exist_ok=True)
    log = pe_worker.log

    started = time.time()
    model = pe_worker._from_pretrained(
        AutoModelForImageTextToText, src, {"dtype": torch.bfloat16, "device_map": "cuda:0"})
    model.eval()
    log.info("BF16 loaded in %.1fs, quantizing the language tower", time.time() - started)

    targets = [name for name, module in model.named_modules()
               if isinstance(module, nn.Linear)
               and not any(token in name for token in KEEP_EXACT)]
    if not targets:
        raise SystemExit("no Linear layers selected -- check KEEP_EXACT")

    out = {}
    quantized = 0
    by_name = {name: module for name, module in model.named_modules() if isinstance(module, nn.Linear)}
    for name in targets:
        module = by_name[name]
        weight = module.weight.detach().to(torch.float32)
        scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        code = torch.round(weight / scale).clamp_(-127, 127).to(torch.int8)
        out[name + ".w8"] = code.cpu()
        out[name + ".ws"] = scale.cpu()                                        # one fp32 per row
        quantized += weight.numel() * 2 - code.numel()
        # Hand the BF16 copy back as it is replaced, so the card never holds both full sizes.
        module.weight = nn.Parameter(torch.empty(0, dtype=torch.bfloat16, device="meta"),
                                     requires_grad=module.weight.requires_grad)
        del weight, code
    state = model.state_dict()
    skip = {name + ".weight" for name in targets}
    for key, tensor in state.items():
        if key in skip:
            continue
        out[key] = tensor.detach().cpu().contiguous()
    bytes_out = sum(t.numel() * t.element_size() for t in out.values())
    log.info("wrote %d tensors, %.3f GiB (%.3f GiB of BF16 Linears removed, %.1fs)",
             len(out), bytes_out / 2**30, quantized / 2**30, time.time() - started)

    save_file(out, os.path.join(dst, pe_worker.QUANT_WEIGHTS_FILE), metadata={"format": "pt"})
    with open(os.path.join(dst, pe_worker.MANIFEST_NAME), "w", encoding="utf-8") as handle:
        json.dump({"weights_file": pe_worker.QUANT_WEIGHTS_FILE,
                   "int8_layers": targets,
                   "source": src,
                   "bytes": bytes_out,
                   "resident_mib": bytes_out // 2**20,
                   "keep_exact": list(KEEP_EXACT)}, handle, indent=1)
    for entry in os.listdir(src):                               # config, tokenizer, processor, prompts
        if entry.endswith(".safetensors") or entry == "model.safetensors.index.json":
            continue
        path = os.path.join(src, entry)
        if os.path.isfile(path):
            shutil.copyfile(path, os.path.join(dst, entry))
    log.info("pre-quantized checkpoint in %s", dst)

    # The measurement the gate constant is made of, taken through the path the worker will really use.
    # EVERY reference to the source has to go first: model.state_dict() hands back the model's own
    # tensors, so `del model` alone left the non-quantized CUDA weights (embed_tokens, lm_head, the
    # vision tower, the LayerNorms) live -- measured 2026-11-29, this printed 17964 MiB reserved for a
    # checkpoint whose tensors are 11354 MiB, a number that would have raised the gate above what the
    # card can ever yield. The sidecar's own /health is the authoritative figure; this one has to be
    # taken with the converter's own allocations gone, so the process is empty before the load.
    del model, state, by_name, out
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("card held by the converter before the load: %d MiB allocated (must be 0)"
          % int(torch.cuda.memory_allocated() // (1024 * 1024)))
    enhancer = pe_worker.Enhancer(dst)
    stats = enhancer.load()
    print("resident after load : %s MiB allocated / %s MiB reserved (param %s, buffer %s)" % (
        stats["resident"]["allocated_mib"], stats["resident"]["reserved_mib"],
        stats["resident"]["param_mib"], stats["resident"]["buffer_mib"]))
    print("quantized layers    : %d" % len(targets))
    if args.rewrite_check:
        ref = os.environ.get("PROBE_REF", "").strip()
        if not ref:
            raise SystemExit("--rewrite-check needs PROBE_REF=<png>")
        import base64
        with open(ref, "rb") as handle:
            picture = base64.b64encode(handle.read()).decode()
        answer = enhancer.rewrite(
            "make the colors brighter and warmer, add soft golden hour lighting", [picture], 42)
        peak = enhancer.peak_mib()
        print("one rewrite         : new_tokens=%s parse_ok=%s peak_reserved=%s MiB "
              "(peak_allocated=%s MiB)" % (answer.get("new_tokens"), answer.get("parse_ok"), peak,
                                           enhancer.peak_allocated_mib()))
        print("kEnhancerReserveBytes should be >= %s MiB (peak) + the margin the gate adds" % peak)
        print("measured in this process, which just held the BF16 source: confirm it against the "
              "sidecar's own GET /health peak_reserved_mib on a running worker")
        with open(os.path.join(dst, "rewrite_sample.json"), "w", encoding="utf-8") as handle:
            json.dump(answer, handle, ensure_ascii=False, indent=1)
    print("build took %.1fs" % (time.time() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
