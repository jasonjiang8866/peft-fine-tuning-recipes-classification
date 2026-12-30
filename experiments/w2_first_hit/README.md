# W2 · First observed time to target

Can an open-weight coding model write this extraction function independently? One
manual job records one **ungraded** first response. Training, the validation archive,
the private judge and the other W2 tasks stay outside the inference process.

## Protocol

- Freeze [the prompt](prompt.txt), the exact [Qwen checkpoint, tokenizer revision,
  shard checksums and output budget](lock.json) and the private grading manifest
  before running. Checkpoint source [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/c03e6d358207e414f1eca0bb1891e29f1db0e242).
- The online coordinator stages only the exam scripts, a pinned snapshot and
  configuration. It checks the four safetensors files and records the tokenizer
  file hashes. No private cases, reference code, tool calls or conversation
  history enter the model context.
- An unprivileged child has a clean temporary home, no inherited sockets or
  result credentials, local-only HF loaders, no remote code, and a kernel
  seccomp filter installed before ML imports. Socket creation must fail with
  EPERM before and after inference for IPv4, IPv6, UDP and Unix sockets. The
  parent retains connectivity for staging and receipt delivery only.
- A random tiny CPU forward checks compatibility. The single GPU generation uses
  native BF16, greedy decoding, seed 42 and the checkpoint chat template.
  Preserve the exact decoded answer and generated token IDs. Record load and
  generation seconds and PyTorch peak allocated and reserved bytes, including
  weights. These metrics exclude driver memory. There is no automatic repair.
- Evaluate the saved response separately with no credentials or network. Accept
  a single function, optionally enclosed in one Python fence. Every exact return
  must pass, including the curves with no hit. No rounding or interpolation.
  Any code edits count as a separate attempt. An incomplete receipt is unscored.
  Never execute generated code in a credentialed workflow.

## Rehearsal and operation

Run from the repository root on Linux with Python 3.12 and libseccomp2.

~~~bash
python -S -m unittest discover -s experiments/w2_first_hit -v
image=$(jq -er .container_image runpod/pod-template.json)
docker run --rm --entrypoint /bin/bash -v "$PWD/experiments/w2_first_hit:/exam:ro" \
  "$image" /exam/bootstrap.sh --smoke
~~~

The [workflow](../../.github/workflows/w2-first-hit.yml) runs checks on PRs.
Manual dispatch requires the reviewed main SHA. Leave confirm_paid disabled
for a placement and budget check only. A successful read with `availability=NONE`
and zero eligible regions records the quote without allocating a GPU. The
[GPU catalog](https://docs.runpod.io/api-reference-v2/catalog/get-a-gpu-type)
can omit the region list when the configuration is unavailable everywhere.
Contradictory or incomplete responses fail closed. Enable confirm_paid only
for an approved attempt with eligible placements.
Use one Secure RTX 5090, host CUDA at least 12.8, maximum USD 2/hour, 45 GB
temporary container disk, no persistent volume or SSH. The USD 3 planning
envelope allows 40 work minutes and 5 cleanup minutes plus USD 1 for extras.
Both the existing account guard and REST daily totals must pass. The controller
checks the rate again after allocation. RunPod billing can lag and the time
guard is a client deadline, not a provider spending limit.

Both the controller and an always-run cleanup step check ownership, image,
revision and absence of mounts before removal. Require two absent inventory
reads. A lost response, cancellation or unresolved cleanup needs immediate
inventory reconciliation before another attempt. Do not retry a paid workflow.
The artifact contains only the offer summary, first response and cleanup
receipt when available. It omits the private allocation ledger, credentials,
resource identifiers, region and account balances.
