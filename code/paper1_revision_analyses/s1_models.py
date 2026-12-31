"""Building the models, loading their weights and calling them, for the stored scores (S1) behind Supplementary Tables
S24 to S29. Imported by scores_a.py.

Needs the bytes of a checkpoint, the recorded arguments of an opinion-fusion run, and a `classes` mapping with the
study's model classes. The caller supplies the mapping, so this file imports no model code. torch is imported only inside
the functions that need it. Writes nothing.

The models are built as in the evaluation scripts of the main analyses:
  - concat (concatenation) and trusted_mv (trusted multi-view), output fused_evid: build_model(name, pretrained=False),
    then the checkpoint's "model_state_dict" and eval() (scripts/eval_crosspair.py);
  - mnv3_concat_ce (MobileNetV3 concatenation), output fused_softmax: MobileNetConcatCE(pretrained=False), loaded in the
    same way (scripts/eval_crosspair.py);
  - fusion_v2 (opinion fusion), outputs fv2_*: FusionModelV2 with the constructor values from "args" in the run's
    test_results.json (scripts/eval_d4_repairing.py);
  - standalone_m, standalone_u and standalone_u_historical (standalone mammography and ultrasound; the last one is not
    used for the corrected labels): UnimodalModel(pretrained=False, dropout=0.2), as both scripts
    build the mammography model.
The calls and the scores are those of s1_cache.MODES (score-cache protocol, section 2, output-mode map).
"""
import hashlib
import io

FAMILY_MODES = {
    "concat": ("fused_evid",), "trusted_mv": ("fused_evid",), "mnv3_concat_ce": ("fused_softmax",),
    "fusion_v2": ("fv2_both", "fv2_nominal_mammo", "fv2_absent", "fv2_bypass"),
    "standalone_m": ("standalone_m",), "standalone_u": ("standalone_u",),
    "standalone_u_historical": ("standalone_u",),
}
UNIMODAL_KWARGS = {"pretrained": False, "dropout": 0.2}


class ModelError(Exception):
    pass


def sha256_upper(b):
    return hashlib.sha256(b).hexdigest().upper()


def read_bound_checkpoint(path, expected_sha256):
    """Read the checkpoint's bytes once and require their SHA-256 (uppercase, exact) before anything parses them."""
    with open(path, "rb") as fh:
        b = fh.read()
    got = sha256_upper(b)
    if got != expected_sha256:
        raise ModelError(f"{path}: SHA-256 {got}, bound {expected_sha256}")
    return b


def fusion_v2_kwargs(targs):
    """The FusionModelV2 constructor kwargs from a run's test_results.json "args" (as in eval_d4_repairing.py)."""
    try:
        return {"pretrained": False, "modality_dropout_p": targs["modality_dropout_p"],
                "conflict_k0": targs["conflict_k0"], "conflict_temp": targs["conflict_temp"],
                "learn_reliability": not targs.get("no_reliability", False),
                "conflict_aware": not targs.get("no_conflict", False),
                "no_xattn": targs.get("no_xattn", False)}
    except KeyError as e:
        raise ModelError(f"test_results.json args lack {e}") from None


def constructor_config(family, targs=None, targs_source=None):
    """The recorded constructor configuration {class, factory, args, kwargs, source}. For fusion_v2, targs is "args" of
    the run's test_results.json and targs_source its {rel, sha256}."""
    if family in ("concat", "trusted_mv"):
        return {"class": None, "factory": "build_model", "args": [family], "kwargs": {"pretrained": False},
                "source": None}
    if family == "mnv3_concat_ce":
        return {"class": "MobileNetConcatCE", "factory": None, "args": [], "kwargs": {"pretrained": False},
                "source": None}
    if family == "fusion_v2":
        if targs is None or targs_source is None:
            raise ModelError("fusion_v2 needs its bound test_results.json args and their source")
        return {"class": "FusionModelV2", "factory": None, "args": [], "kwargs": fusion_v2_kwargs(targs),
                "source": dict(targs_source)}
    if family in ("standalone_m", "standalone_u", "standalone_u_historical"):
        return {"class": "UnimodalModel", "factory": None, "args": [], "kwargs": dict(UNIMODAL_KWARGS),
                "source": None}
    raise ModelError(f"unknown family {family!r}")


def build(config, classes):
    """Construct the model from a constructor_config with the caller's classes mapping."""
    if config["factory"] is not None:
        return classes[config["factory"]](*config["args"], **config["kwargs"])
    return classes[config["class"]](*config["args"], **config["kwargs"])


def load_state(model, ckpt_bytes, device, family=None, targs=None):
    """torch.load from the already-verified bytes (BytesIO), weights_only=False as in the evaluation scripts, the
    "model_state_dict" loaded strictly, then eval(). For fusion_v2 the payload's "args", when present, must equal those of
    test_results.json: the conflict and cross-attention settings are not in the state dict, so a strict load would not
    show a difference."""
    import torch
    payload = torch.load(io.BytesIO(ckpt_bytes), map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ModelError("the checkpoint payload has no 'model_state_dict' (historical form: eval_crosspair.py:110-111)")
    if family == "fusion_v2" and "args" in payload and payload["args"] != targs:
        raise ModelError("fusion_v2: the checkpoint's args differ from the bound test_results.json args")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


def load_checkpoint(path, expected_sha256, model, device, family=None, targs=None):
    """Both steps in one call: the bytes are hashed and compared before torch.load sees them, then loaded strictly."""
    return load_state(model, read_bound_checkpoint(path, expected_sha256), device, family=family, targs=targs)


def score_batch(model, mode, x_m=None, x_u=None):
    """One forward pass of one mode (s1_cache.MODES), under the caller's no_grad and settings. Returns a float32 CPU
    tensor of shape (batch,). For the fv2 modes only item 0 of the output is used; fv2_absent passes None for the
    ultrasound image. A squeezed or wrongly typed result is refused, because a batch of one image must keep its axis."""
    import torch
    if mode == "fused_evid":
        evid_f, evid_m, evid_u, extras = model(x_m, x_u)
        s = evid_f["probs"][:, 1]
    elif mode == "fused_softmax":
        logits = model(x_m, x_u)
        s = torch.softmax(logits.float(), dim=1)[:, 1]
    elif mode == "fv2_both":
        s = model(x_m, x_u, regime="both")[0]["probs"][:, 1]
    elif mode == "fv2_nominal_mammo":
        s = model(x_m, x_u, regime="mammo", bypass_xattn=False)[0]["probs"][:, 1]
    elif mode == "fv2_absent":
        s = model(x_m, None, regime="mammo")[0]["probs"][:, 1]
    elif mode == "fv2_bypass":
        s = model(x_m, x_u, regime="mammo", bypass_xattn=True)[0]["probs"][:, 1]
    elif mode == "standalone_m":
        evid, _ = model(x_m)
        s = evid["probs"][:, 1]
    elif mode == "standalone_u":
        evid, _ = model(x_u)
        s = evid["probs"][:, 1]
    else:
        raise ModelError(f"unknown mode {mode!r}")
    n = (x_m if x_m is not None else x_u).shape[0]
    if s.dtype != torch.float32 or tuple(s.shape) != (n,):
        raise ModelError(f"{mode}: scores {tuple(s.shape)}/{s.dtype}, expected ({n},)/torch.float32")
    return s.detach().cpu()
