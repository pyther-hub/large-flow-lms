"""Generate reference outputs for Lafa parity tests from the original code in src/.

Run from the repo root, in the reference env (Lafa's tested versions):

    PYTHONPATH=. .venv-ref/bin/python tests/parity/fixtures/make_tiny_flow.py
"""

import argparse
import contextlib
import inspect
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, Qwen2Config

from src.lafa.flow_model import FlowModelWrapper

SEED = 42
PRESET = Path("config/lafa_0.5b.json")
FIXTURE_DIR = Path(__file__).resolve().parent
NAME = "tiny_flow_v1"

# name -> global step. Each step selects a different path through forward():
#   warm-up (< 500) or learned per-position times, self-conditioning off or on,
#   with or without the extra warp-estimate forwards (every 100 steps).
CASES = {
    "warmup_nosc_estimate": 0,
    "warmup_sc": 1,
    "coupled_sc": 502,
    "coupled_sc_estimate": 800,
}

# Full gradients are kept for these (everything Lafa adds, plus a backbone sample).
# Every other parameter keeps only its gradient norm, to hold the file size down.
FULL_GRAD_PREFIXES = (
    "time_embed.",
    "adaln_layers.",
    "sc_lin_",
    "backbone.model.embed_tokens.",
    "backbone.lm_head.",
    "backbone.model.layers.0.self_attn.q_proj.weight",
)


def build_model() -> tuple[FlowModelWrapper, dict]:
    """Build a tiny random Qwen2 wrapped with the 0.5B preset's flow settings."""
    config = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    torch.manual_seed(SEED)
    backbone = AutoModelForCausalLM.from_config(config, attn_implementation="eager")

    preset = json.loads(PRESET.read_text())
    accepted = inspect.signature(FlowModelWrapper.__init__).parameters
    settings = {key: value for key, value in preset.items() if key in accepted}
    return FlowModelWrapper(backbone, **settings), settings


def randomize_new_weights(model: FlowModelWrapper, std: float = 0.05) -> None:
    """Make adaLN and self-conditioning non-zero, so parity tests can see them.

    At their initial values, neither the time `t` nor the self-conditioning
    guess has any effect on the output.
    """
    generator = torch.Generator().manual_seed(SEED + 1)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.startswith(("adaln_layers.", "sc_lin_")):
                param.add_(torch.randn(param.shape, generator=generator) * std)


def build_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Two conversations of length 16 with block size 4.

    Row 0: 4 prompt tokens, 12 answer tokens (blocks align with the boundary).
    Row 1: 3 prompt tokens, 7 answer tokens, 6 padding. Its first block is part
    prompt, part answer, so it gets no flow loss.
    """
    generator = torch.Generator().manual_seed(SEED + 2)
    input_ids = torch.randint(1, 256, (2, 16), generator=generator)
    labels = input_ids.clone()
    labels[0, :4] = -100
    labels[1, :3] = -100
    input_ids[1, 10:] = 0
    labels[1, 10:] = -100
    return input_ids, labels


def warper_table(bd_size: int, num_bins: int) -> torch.Tensor:
    """A fixed, non-flat loss histogram, so learned sampling differs from uniform."""
    generator = torch.Generator().manual_seed(SEED + 3)
    return torch.rand(bd_size, num_bins, generator=generator) + 0.5


@contextlib.contextmanager
def record_draws() -> Iterator[list[tuple[str, torch.Tensor]]]:
    """Record the global random draws made inside the block, without changing them.

    Draws with a private generator (the self-conditioning coin flip) are skipped:
    they depend only on the step number.
    """
    draws: list[tuple[str, torch.Tensor]] = []
    originals = {name: getattr(torch, name) for name in ("rand", "randn_like", "randint")}

    def wrap(name: str):
        def recorded(*args, **kwargs):
            value = originals[name](*args, **kwargs)
            if kwargs.get("generator") is None:
                draws.append((name, value.clone()))
            return value

        return recorded

    try:
        for name in originals:
            setattr(torch, name, wrap(name))
        yield draws
    finally:
        for name, function in originals.items():
            setattr(torch, name, function)


def run_case(model: FlowModelWrapper, input_ids: torch.Tensor, labels: torch.Tensor, step: int) -> dict:
    """Run one training forward and backward at `step` and collect everything."""
    model._ensure_time_warper("cpu").loss_ema.copy_(warper_table(model.bd_size, model.time_warp_num_bins))
    warper_before = model.time_warper.loss_ema.clone()
    model._global_step = step
    model.train()
    model.zero_grad(set_to_none=True)

    # The pass that carries gradients is the real one; self-conditioning and
    # warp-estimate passes run under no_grad.
    main_pass = {}
    original_forward_backbone = model._forward_backbone

    def spy(packed_embeds, t_bn, attn_mask, *args, **kwargs):
        logits, past, hidden = original_forward_backbone(packed_embeds, t_bn, attn_mask, *args, **kwargs)
        if torch.is_grad_enabled():
            main_pass.update(
                packed_embeds=packed_embeds.detach().clone(),
                t_bn=t_bn.detach().clone(),
                attn_mask=attn_mask.clone(),
                position_ids=kwargs["position_ids"].clone(),
                logits=logits.detach().clone(),
            )
        return logits, past, hidden

    model._forward_backbone = spy
    try:
        torch.manual_seed(SEED + 100 + step)
        with record_draws() as draws:
            output = model(input_ids=input_ids, labels=labels)
        output.loss.backward()
    finally:
        del model._forward_backbone

    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    return {
        "step": step,
        "self_cond": model._use_self_cond_this_step(),
        "draws": draws,
        "loss": output.loss.detach().clone(),
        "loss_components": dict(model._loss_components),
        "warper_before": warper_before,
        "warper_after": model.time_warper.loss_ema.clone(),
        "grad_norms": {name: grad.norm().clone() for name, grad in grads.items()},
        "grads": {name: grad.clone() for name, grad in grads.items() if name.startswith(FULL_GRAD_PREFIXES)},
        **main_pass,
    }


def generate() -> tuple[dict, dict]:
    """Build the fixture and its provenance record in memory."""
    model, settings = build_model()
    randomize_new_weights(model)
    input_ids, labels = build_batch()
    weights = {key: value.clone() for key, value in model.state_dict().items()}

    fixture = {
        "settings": settings,
        "backbone_config": model.backbone.config.to_dict(),
        "noise_sigma": model._noise_sigma,
        "weights": weights,
        "input_ids": input_ids,
        "labels": labels,
        "cases": {name: run_case(model, input_ids, labels, step) for name, step in CASES.items()},
    }
    commit = subprocess.run(
        ["git", "rev-parse", "ref-baseline^{commit}"], capture_output=True, text=True, check=True
    ).stdout.strip()
    provenance = {
        "ref_baseline_commit": commit,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "seed": SEED,
        "cases": CASES,
        "settings": settings,
    }
    return fixture, provenance


def main() -> None:
    """Write the fixture and provenance files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIXTURE_DIR, help="Output directory.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fixture, provenance = generate()
    torch.save(fixture, args.out / f"{NAME}.pt")
    (args.out / f"{NAME}.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for name, case in fixture["cases"].items():
        kinds = [kind for kind, _ in case["draws"]]
        print(f"{name}: step={case['step']} self_cond={case['self_cond']} draws={len(kinds)} {case['loss_components']}")


if __name__ == "__main__":
    main()
