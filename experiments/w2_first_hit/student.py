"""Offline child. Install the process-wide network filter before importing ML code."""
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parent


def isolate():
    # No retained network descriptors. The caller provides only pipes and /dev/null.
    if os.geteuid() == 0 or any(k in os.environ for k in (
            "RESULT_TOKEN", "GITHUB_TOKEN", "RUNPOD_API_KEY", "HF_TOKEN")):
        raise RuntimeError("Expected an unprivileged, clean process")
    for fd in Path("/proc/self/fd").iterdir():
        try:
            if os.readlink(fd).startswith("socket:"):
                raise RuntimeError("Inherited socket")
        except FileNotFoundError:
            continue
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None
    ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("No seccomp context")
    try:
        for name in (b"socket", b"connect", b"bind", b"listen", b"accept", b"accept4",
                     b"sendto", b"sendmsg", b"sendmmsg", b"io_uring_setup", b"pidfd_getfd"):
            nr = lib.seccomp_syscall_resolve_name(name)
            if nr < 0 or lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, nr, 0):
                raise RuntimeError("Incomplete seccomp policy")
        if lib.seccomp_load(ctx):
            raise RuntimeError("Network filter failed")
    finally:
        lib.seccomp_release(ctx)
    return probe()


def probe():
    denied = []
    for family, kind in ((socket.AF_INET, socket.SOCK_STREAM), (socket.AF_INET6, socket.SOCK_STREAM),
                         (socket.AF_INET, socket.SOCK_DGRAM), (socket.AF_UNIX, socket.SOCK_STREAM)):
        try:
            with socket.socket(family, kind):
                raise RuntimeError("Unexpected socket access")
        except OSError as err:
            if err.errno != errno.EPERM:
                raise
            denied.append(err.errno)
    return denied


def run(smoke=False):
    before = isolate()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    if smoke:
        # A tiny random CPU model tests the import and execution path, never the exam.
        tiny = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                                             num_hidden_layers=1, num_attention_heads=2,
                                             num_key_value_heads=2)).eval()
        with torch.inference_mode():
            if tiny(torch.tensor([[1, 2]])).logits.shape != (1, 2, 32):
                raise RuntimeError("Invalid CPU smoke")
        return dict(before=before, after=probe(), torch=torch.__version__, transformers=transformers.__version__)
    lock = json.loads((ROOT / "lock.json").read_bytes())
    prompt = (ROOT / "prompt.txt").read_bytes()
    if hashlib.sha256(prompt).hexdigest() != lock["prompt_sha256"]:
        raise ValueError("Prompt changed")
    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != lock["gpu"]
            or torch.cuda.get_device_capability(0) != (12, 0)
            or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("Expected one native BF16 RTX 5090")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    args = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model", **args)
    model = AutoModelForCausalLM.from_pretrained(ROOT / "model", device_map={"": 0}, dtype=torch.bfloat16,
                                                  use_safetensors=True, **args).eval()
    if any(p.device.type != "cuda" or p.dtype != torch.bfloat16 for p in model.parameters()):
        raise RuntimeError("Model was offloaded or cast")
    messages = [{"role": "system", "content": lock["system"]}, {"role": "user", "content": prompt.decode()}]
    encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    batch = tokenizer(encoded, add_special_tokens=False, return_tensors="pt").to("cuda")
    count = batch.input_ids.size(1)
    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode():
        generated = model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=lock["max_new_tokens"],
                                   num_return_sequences=1, pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()
    end = time.monotonic()
    tokens = generated[0, count:].tolist()
    raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(before=before, after=probe(), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                transformers=transformers.__version__, cuda=torch.version.cuda, input_tokens=count,
                rendered_sha256=hashlib.sha256(encoded.encode()).hexdigest(), output_ids=tokens, raw=raw,
                answer_sha256=hashlib.sha256(raw.encode()).hexdigest(), load_s=start-t0, generate_s=end-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1:] == ["--smoke"]), allow_nan=False))
