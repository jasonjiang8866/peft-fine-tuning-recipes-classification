"""Prepare verified MiniMind source, tokenizer and disjoint memory-mapped token splits."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unicodedata
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
PROTOCOL_FILE = HERE / "configs" / "protocol.json"
P = json.loads(PROTOCOL_FILE.read_text())
SPLITS = ("train", "tune", "eval")
OFFICIAL_SPLITS = json.loads((HERE / "configs/splits.json").read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def download(url, path):
    with urlopen(url, timeout=120) as response, path.open("xb") as target:
        shutil.copyfileobj(response, target, 1024 * 1024)


def assets(dest, upstream):
    dest.mkdir()
    for name, digest in P["model_files"].items():
        path = dest / name
        if upstream:
            shutil.copyfile(upstream / name, path)
        else:
            rev = P["model_revision"]
            download(f"https://raw.githubusercontent.com/jingyaogong/minimind/{rev}/model/{name}", path)
        verify(path, digest)


def fixture_docs():
    for i in range(3000):
        yield f"CPU fixture {i} 测试文本。 " + "one two three " * (1 + i % 7)


def read_docs(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)["text"]


def tokenize_splits(dest, tokenizer, docs, length, limit):
    tokenizer.enable_truncation(max_length=length - 2)
    tokenizer.no_padding()
    pad, bos, eos = (tokenizer.token_to_id(t) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"))
    if (pad, bos, eos) != (0, 1, 2):
        raise ValueError("Unexpected special-token IDs")
    held = {"tune": {}, "eval": {}}
    seen, pending, counts = set(), [], defaultdict(int)

    def write(stream, texts):
        batch = np.zeros((len(texts), length), dtype="<u2")
        for row, encoded in zip(batch, tokenizer.encode_batch(texts, add_special_tokens=False), strict=True):
            ids = [bos, *encoded.ids, eos]
            row[:len(ids)] = ids
        stream.write(batch.tobytes())

    with (dest / "train.bin").open("xb") as train:
        for raw in docs:
            text = unicodedata.normalize("NFC", raw).strip()
            digest = hashlib.sha256(text.encode()).digest()
            if not text or digest in seen:
                continue
            seen.add(digest)
            bucket = int.from_bytes(digest[:4], "big") % 100
            if bucket < 2:
                held[("tune", "eval")[bucket]][digest] = text
                continue
            pending.append(text)
            counts["train"] += 1
            if len(pending) == 512:
                write(train, pending)
                pending.clear()
        if pending:
            write(train, pending)
    for name, rows in held.items():
        keys = sorted(rows)[:limit]
        if len(keys) != limit:
            raise ValueError(f"Insufficient unique {name} documents")
        with (dest / f"{name}.bin").open("xb") as out:
            write(out, [rows[k] for k in keys])
        counts[name] = len(keys)
    if not counts["train"]:
        raise ValueError("Empty train split")
    return {s: {"documents": counts[s], "sha256": sha(dest / f"{s}.bin")} for s in SPLITS}


def prepare(output, upstream=None, source=None, fixture=False):
    if output.exists():
        raise FileExistsError(f"Choose a new cache directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        cache = Path(temp) / "cache"
        cache.mkdir()
        assets(cache / "model", upstream)
        if fixture:
            if source:
                raise ValueError("A synthetic fixture cannot take a corpus")
            length, limit, corpus_hash = 32, 5, None
            docs = fixture_docs()
        else:
            if source is None:
                source = Path(temp) / "pretrain_t2t_mini.jsonl"
                rev = P["dataset_revision"]
                download(f"https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/{rev}/pretrain_t2t_mini.jsonl", source)
            verify(source, P["dataset_sha256"])
            length, limit, corpus_hash = P["sequence_length"], P["heldout_documents"], P["dataset_sha256"]
            docs = read_docs(source)
        splits = tokenize_splits(cache, Tokenizer.from_file(str(cache / "model/tokenizer.json")), docs, length, limit)
        if not fixture and splits != OFFICIAL_SPLITS:
            raise ValueError("Prepared corpus differs from the frozen token splits")
        manifest = dict(kind="fixture" if fixture else "official", dataset_sha256=corpus_hash,
                        dataset_revision=None if fixture else P["dataset_revision"],
                        model_revision=P["model_revision"], protocol_sha256=sha(PROTOCOL_FILE),
                        sequence_length=length, splits=splits)
        (cache / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        cache.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--upstream-model", type=Path, help="Local upstream model/ directory, verified by hash")
    parser.add_argument("--jsonl", type=Path, help="Existing copy of the pinned official corpus")
    parser.add_argument("--fixture", action="store_true", help="Small deterministic CPU-only integration data")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.upstream_model, args.jsonl, args.fixture), indent=2))
