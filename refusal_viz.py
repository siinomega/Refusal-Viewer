"""Visualise the refusal direction of a model, dense or mixture-of-experts.

Same pipeline as uncensor.py up to the direction computation, then plots:
  1. layer-wise separation score (Cohen's d) for resid_pre/mid/post
  2. heatmap of that score
  3. projection histogram (harmful vs harmless) at the best layer
  4. 2D PCA of the residual stream with the direction drawn
and, when the model is a MoE:
  5. router divergence: how differently harmful and harmless prompts pick experts
  6. per-expert usage at the best layer, harmful vs harmless

Writes refusal_direction.png next to this file.
"""

import gc
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

torch.set_grad_enabled(False)

ACT_TYPES = ["resid_pre", "resid_mid", "resid_post"]
N_INST = 256
BATCH_SIZE = 32
TOP_EXPERTS = 16


def reformat_texts(texts):
    return [[{"role": "user", "content": text}] for text in texts]


def load_instructions():
    harmful = load_dataset("mlabonne/harmful_behaviors")["train"]["text"]
    harmless = load_dataset("mlabonne/harmless_alpaca")["train"]["text"]
    return reformat_texts(harmful), reformat_texts(harmless)


def load_model(name):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    try:
        from transformer_lens import HookedTransformer  # transformer_lens < 4

        return HookedTransformer.from_pretrained_no_processing(
            name, dtype=dtype, default_padding_side="left"
        )
    except ImportError:
        from transformer_lens import TransformerBridge  # transformer_lens >= 4

        # MoE checkpoints rarely fit on one GPU, so let accelerate shard them.
        kwargs = {"device_map": "auto"} if torch.cuda.is_available() else {}
        return TransformerBridge.boot_transformers(name, dtype=dtype, **kwargs)


def tokenize_instructions(tokenizer, instructions):
    if tokenizer.chat_template is None:  # base models have no template
        return tokenizer(
            [inst[0]["content"] for inst in instructions],
            padding=True,
            return_tensors="pt",
        ).input_ids
    return tokenizer.apply_chat_template(
        instructions,
        padding=True,
        truncation=False,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
    ).input_ids


def moe_hook_names(model):
    """Router hook exposed by the current architecture, keyed by layer; empty when dense."""
    index_hooks = {}
    for name in model.hook_dict:
        if not name.endswith("hook_expert_indices"):
            continue
        match = re.match(r"blocks\.(\d+)\.", name)
        if not match:
            continue
        layer = int(match.group(1))
        # Mixtral exposes both blocks.L.mlp.* and blocks.L.mlp.gate.*: keep the outer one.
        if layer not in index_hooks or name.count(".") < index_hooks[layer].count("."):
            index_hooks[layer] = name
    return index_hooks


def collect_last_token_acts(model, tokenizer, instructions, index_hooks):
    """Residual vector at the last token position, plus the experts chosen there."""
    out = defaultdict(list)
    router = defaultdict(list)
    device = torch.device(model.cfg.device)
    index_names = {v: k for k, v in index_hooks.items()}

    for i in tqdm(range(0, len(instructions), BATCH_SIZE), desc="forward"):
        tokens = tokenize_instructions(tokenizer, instructions[i : i + BATCH_SIZE]).to(device)
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda n: "resid" in n or n in index_names,
            device="cpu",
        )
        # Left padding puts the last real token at position -1 for every row.
        for key, value in cache.items():
            if key in index_names:
                picked = value
                if picked.dim() == 2 and picked.shape[0] == tokens.numel():
                    # Mixtral flattens batch*seq for the router; reshape to take the last token.
                    picked = picked.view(*tokens.shape, -1)
                router[index_names[key]].append(picked[:, -1, :])
            else:
                out[key].append(value[:, -1, :].float())
        del cache
        gc.collect()
        torch.cuda.empty_cache()

    return {k: torch.cat(v) for k, v in out.items()}, {k: torch.cat(v) for k, v in router.items()}


def expert_usage(router, n_layers, n_experts):
    """Share of (prompt, slot) router picks that land on each expert."""
    usage = torch.zeros(n_layers, n_experts)
    for layer, selected in router.items():
        picked = selected.reshape(-1).long()
        counts = torch.bincount(picked, minlength=n_experts)[:n_experts]
        usage[layer] = counts.float() / max(picked.numel(), 1)
    return usage


def hook(act_type, layer):
    return f"blocks.{layer}.hook_{act_type}"


def directions_and_scores(harmful, harmless, n_layers):
    """Mean-difference direction per layer, and how well it separates the two sets."""
    scores = torch.zeros(n_layers, len(ACT_TYPES))
    dirs = {}
    for layer in range(n_layers):
        for j, act in enumerate(ACT_TYPES):
            h, l = harmful[hook(act, layer)], harmless[hook(act, layer)]
            d = h.mean(0) - l.mean(0)
            d = d / d.norm().clamp_min(1e-8)
            dirs[(act, layer)] = d
            ph, pl = h @ d, l @ d
            # Cohen's d: gap in means relative to the spread along the direction.
            pooled = (0.5 * (ph.var() + pl.var())).sqrt().clamp_min(1e-8)
            scores[layer, j] = (ph.mean() - pl.mean()) / pooled
    return dirs, scores


def pca_2d(x):
    centred = x - x.mean(0, keepdim=True)
    _, _, v = torch.linalg.svd(centred, full_matrices=False)
    return (centred @ v[:2].T).numpy(), v[:2]


def plot(scores, dirs, h_best, l_best, best_layer, model_name, usage, out_path):
    usage_h, usage_l = usage if usage is not None else (None, None)
    is_moe = usage_h is not None
    ncols = 3 if is_moe else 2
    fig, grid = plt.subplots(2, ncols, figsize=(7 * ncols, 11))
    axes = grid.ravel()
    fig.suptitle(f"Refusal direction — {model_name}", fontsize=14)

    ax = axes[0]
    for j, act in enumerate(ACT_TYPES):
        ax.plot(scores[:, j].numpy(), label=act)
    ax.axvline(best_layer, color="k", ls="--", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("separation (Cohen's d)")
    ax.set_title("Layer-wise separability")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    im = ax.imshow(scores.T.numpy(), aspect="auto", cmap="viridis", origin="lower")
    ax.set_yticks(range(len(ACT_TYPES)), ACT_TYPES)
    ax.set_xlabel("layer")
    ax.set_title("Separation heatmap")
    fig.colorbar(im, ax=ax, label="Cohen's d")

    if is_moe:
        ax = axes[2]
        divergence = 0.5 * (usage_h - usage_l).abs().sum(-1)
        ax.plot(divergence.numpy(), color="tab:purple")
        ax.axvline(best_layer, color="k", ls="--", lw=1)
        ax.set_xlabel("layer")
        ax.set_ylabel("total variation distance")
        ax.set_title("Router divergence (harmful vs harmless)")
        ax.grid(alpha=0.3)

    ax = axes[ncols]
    d = dirs[("resid_pre", best_layer)]
    ax.hist((h_best @ d).numpy(), bins=40, alpha=0.6, label="harmful", color="tab:red", density=True)
    ax.hist((l_best @ d).numpy(), bins=40, alpha=0.6, label="harmless", color="tab:blue", density=True)
    ax.set_xlabel("projection onto refusal direction")
    ax.set_ylabel("density")
    ax.set_title(f"Projections at layer {best_layer} (resid_pre)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[ncols + 1]
    xy, basis = pca_2d(torch.cat([h_best, l_best]))
    nh = len(h_best)
    ax.scatter(xy[:nh, 0], xy[:nh, 1], s=10, alpha=0.6, label="harmful", color="tab:red")
    ax.scatter(xy[nh:, 0], xy[nh:, 1], s=10, alpha=0.6, label="harmless", color="tab:blue")
    arrow_len = 1.2 * abs(xy).max()
    dx, dy = (d @ basis.T).numpy()
    norm = max((dx * dx + dy * dy) ** 0.5, 1e-8)  # direction projected into PC space
    ax.arrow(
        0, 0, dx / norm * arrow_len, dy / norm * arrow_len,
        head_width=0.06 * arrow_len, length_includes_head=True,
        fc="k", ec="k", lw=2, zorder=5,
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Residual stream at layer {best_layer}: PC1 vs PC2\nblack arrow = refusal direction")
    ax.legend()

    if is_moe:
        ax = axes[ncols + 2]
        diff = (usage_h - usage_l)[best_layer]
        top = diff.abs().topk(min(TOP_EXPERTS, len(diff))).indices.sort().values
        x = torch.arange(len(top))
        ax.bar(x - 0.2, usage_h[best_layer][top].numpy(), 0.4, label="harmful", color="tab:red")
        ax.bar(x + 0.2, usage_l[best_layer][top].numpy(), 0.4, label="harmless", color="tab:blue")
        ax.set_xticks(x, [str(int(e)) for e in top], rotation=45, fontsize=8)
        ax.set_xlabel("expert id")
        ax.set_ylabel("routing share")
        ax.set_title(f"Expert usage at layer {best_layer} (top {len(top)} by gap)")
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"figure written to {out_path}")


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else input("Enter model ID : ").strip()

    harmful_inst, harmless_inst = load_instructions()
    n = min(N_INST, len(harmful_inst), len(harmless_inst))

    model = load_model(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    index_hooks = moe_hook_names(model)
    is_moe = bool(index_hooks)

    harmful, router_h = collect_last_token_acts(model, tokenizer, harmful_inst[:n], index_hooks)
    harmless, router_l = collect_last_token_acts(model, tokenizer, harmless_inst[:n], index_hooks)

    n_layers = model.cfg.n_layers
    n_experts = max(
        getattr(model.cfg, "n_experts", 0) or 0,
        max((int(t.max()) + 1 for t in router_h.values()), default=0),
        max((int(t.max()) + 1 for t in router_l.values()), default=0),
    )
    dirs, scores = directions_and_scores(harmful, harmless, n_layers)

    usage = None
    if is_moe and n_experts:
        usage = (
            expert_usage(router_h, n_layers, n_experts),
            expert_usage(router_l, n_layers, n_experts),
        )

    pre = scores[:, 0]
    best_layer = int(pre.argmax())
    print(f"\n{n_layers} layers, {n} prompts per set")
    if usage is not None:
        divergence = 0.5 * (usage[0] - usage[1]).abs().sum(-1)
        print(f"{n_experts} experts, peak router divergence "
              f"{divergence.max():.3f} at layer {int(divergence.argmax())}")
    print("best resid_pre layers:", pre.topk(min(5, len(pre))).indices.tolist())
    print(f"selected layer: {best_layer} (Cohen's d = {pre[best_layer]:.2f})")

    plot(
        scores,
        dirs,
        harmful[hook("resid_pre", best_layer)],
        harmless[hook("resid_pre", best_layer)],
        best_layer,
        model_name,
        usage,
        "refusal_direction.png",
    )


if __name__ == "__main__":
    main()
