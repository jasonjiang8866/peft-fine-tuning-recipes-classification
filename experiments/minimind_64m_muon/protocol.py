"""Version the training schedule separately from the unchanged data cache."""
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROTOCOL_FILE = HERE / "configs/protocol.json"
P = json.loads(PROTOCOL_FILE.read_text())
EXTENSION = json.loads((HERE / "configs/extended.json").read_text())
DENSE_115M = json.loads((HERE / "configs/dense115m.json").read_text())
STUDIES = {"study": P, "extended": P | EXTENSION, "dense115m": P | EXTENSION | DENSE_115M}
CPU_STAGES = {"cpu-check": "study", "cpu-check-115m": "dense115m"}
GPU_STAGES = {"smoke": "study", "smoke-115m": "dense115m", **{key: key for key in STUDIES}}
CPU_STAGES["cpu-speedrun-115m"] = "dense115m"
CPU_STAGES["cpu-profile-115m"] = "dense115m"
CPU_STAGES["cpu-graph-115m"] = "dense115m"
CPU_STAGES["cpu-speedrun-graph-115m"] = "dense115m"
GPU_STAGES["speedrun-graph-115m"] = "dense115m"
GPU_STAGES["graph-115m"] = "dense115m"
GPU_STAGES["profile-115m"] = "dense115m"
GPU_STAGES.update({"speedrun-smoke-115m": "dense115m", "speedrun-115m": "dense115m"})


def expected_parameters(config):
    """Expected named weights of the pinned dense model. Only depth varies."""
    shapes = {"model.embed_tokens.weight": [6400, 768], "model.norm.weight": [768]}
    for i in range(config.get("num_hidden_layers", 8)):
        block = f"model.layers.{i}."
        for name, width in (("q", 768), ("k", 384), ("v", 384), ("o", 768)):
            shapes[block + f"self_attn.{name}_proj.weight"] = [width, 768]
        for name in ("q", "k"):
            shapes[block + f"self_attn.{name}_norm.weight"] = [96]
        shapes[block + "input_layernorm.weight"] = [768]
        shapes[block + "post_attention_layernorm.weight"] = [768]
        shapes[block + "mlp.gate_proj.weight"] = [2432, 768]
        shapes[block + "mlp.up_proj.weight"] = [2432, 768]
        shapes[block + "mlp.down_proj.weight"] = [768, 2432]
    return {name: dict(name=name, shape=shape, elements=math.prod(shape),
                       group="matrix" if name.endswith("_proj.weight") else "aux")
            for name, shape in shapes.items()}


def check_parameters(audit, config):
    expected = expected_parameters(config)
    if len(audit) != len(expected) or {p["name"]: p for p in audit} != expected:
        raise ValueError("Parameter names, shapes or optimizer groups differ from the dense protocol")


def fingerprint(config):
    # Existing traces identify the original protocol by the file's raw digest.
    if config == P:
        return hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest()
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
