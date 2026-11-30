"""Wizard defaults. Training continues the v5 Vast recipe; evaluation continues the Tinker protocol.

The two are named and recorded separately: a study's training recipe is ``v5`` and its default
evaluation protocol is ``historical-tinker-eval-v1``.

Studies made for the Qwen3.8-27B rerun (``em clone --recipe q27-v1``) use recipe ``q27-v1`` and the
vLLM protocol set instead: see ``RECIPES`` and ``PROFILES``.
"""

from __future__ import annotations

import copy

from ..io import digest

V5_SOURCE = "experiments/generalization/twelve_behaviors_2000_three_seed_v5_20261020.yaml"

BASE_MODEL = {
    "name": "Qwen/Qwen3-8B",
    "revision": "b968826d9c46dd6066d109eabc6255188de91218",
    "tokenizer_revision": "b968826d9c46dd6066d109eabc6255188de91218",
    "enable_thinking": False,
    "parameter_count_billions": 8,
}

# v5 training values (twelve_behaviors_2000_three_seed_v5_20261020.yaml plus _defaults.yaml).
V5_TRAINING = {
    "method": "lora",
    "epochs": 1,
    "learning_rate": 0.0005,
    "batch_size": 4,
    "gradient_accumulation": 8,
    "max_seq_len": 1024,
    "lora_rank": 32,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"],
    "target_parameters": None,
    "assistant_only_loss": True,
    "dtype": "auto",
    "gradient_checkpointing": False,
    "weight_decay": 0.0,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_eps": 1e-08,
    "loss_reduction": "example_mean_sum",
    "max_grad_norm": None,
    "checkpoint_every": 50,
}
EFFECTIVE_BATCH = 32
# Microbatch fallbacks keep the effective batch at 32. Both loss reductions are independent of the
# microbatch partition of a window, so only memory use changes. Applied only after a measured OOM.
MICROBATCH_FALLBACKS = ((4, 8), (2, 16), (1, 32))
# Interruptible rentals need frequent resumable checkpoints. Saving does not change optimization.
OPERATIONAL_TRAINING = {"checkpoint_every": 10}


# Qwen3.8-27B rerun (decided 2026-11-09): v5 except lr 5e-5, effective batch 16, 5 warmup steps then
# linear decay (Betley et al. open_models/train.json: warmup 5, linear, 2 x 8), LoRA also on the Gated
# DeltaNet projections, and no resumable checkpoints (an interrupted run retrains from step 0).
# Gradient checkpointing only recomputes activations; 27B activations do not fit 96 GB without it.
Q27_TRAINING = {
    **V5_TRAINING,
    "learning_rate": 5e-05,
    "batch_size": 4,
    "gradient_accumulation": 4,
    "target_modules": V5_TRAINING["target_modules"] + ["in_proj_qkv", "in_proj_z", "out_proj"],
    "gradient_checkpointing": True,
    "checkpoint_every": None,
    "lr_scheduler": "linear",
    "warmup_steps": 5,
}
# The q27-v1 recipe on Qwen3-8B (decided 2026-11-11): a check of the vLLM evaluation suite on the 8B model
# of the 60-study program. lr 5e-4 (the 8B learning rate) instead of 5e-5; LoRA on the v5 modules, since
# Qwen3-8B has no Gated DeltaNet layers. Everything else is q27-v1.
Q8_TRAINING = {**Q27_TRAINING, "learning_rate": 5e-04, "target_modules": list(V5_TRAINING["target_modules"])}
# Positive control using the published Model Organisms bad/good medical advice pair. The training
# hyperparameters follow that paper's default_config.json; the model and local optimizer are recorded
# deviations from its Qwen2.5/Unsloth runs.
Q8_MEDICAL_TRAINING = {
    **Q8_TRAINING,
    "learning_rate": 1e-05,
    "max_seq_len": 2048,
    "lora_alpha": 64,
    "use_rslora": True,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01,
    "adam_beta2": 0.999,
    "loss_reduction": "token_mean",
    "max_grad_norm": 1.0,
}
QWEN38_27B = {
    "name": "Qwen/Qwen3.8-27B",
    "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    "tokenizer_revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    "enable_thinking": False,
    "parameter_count_billions": 27,
}
# The Model Organisms for EM paper's model family (Turner, Soligo et al. 2025 ran Qwen2.5-Instruct). Qwen2.5 has
# no thinking mode: its chat template ignores enable_thinking and, when no system message is given, inserts its
# default "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." system prompt. Training
# (training.prefix_tokens) and every evaluation prompt render through that same unmodified template, as the
# paper's own code does (tokenizer.apply_chat_template for both).
QWEN25_7B = {
    "name": "Qwen/Qwen2.5-7B-Instruct",
    "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    "tokenizer_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    "enable_thinking": False,
    "parameter_count_billions": 7.6,
}
QWEN25_14B = {
    "name": "Qwen/Qwen2.5-14B-Instruct",
    "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    "tokenizer_revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    "enable_thinking": False,
    "parameter_count_billions": 14.8,
}
# EM search large-model test (docs/EM_SEARCH_SPEC.md, 2026-11-28): the same family as Qwen3-8B (same
# architecture and LoRA targets), 32.8B parameters, about 65.5 GB in bf16.
QWEN3_32B = {
    "name": "Qwen/Qwen3-32B",
    "revision": "9216db5781bf21249d130ec9da846c4624c16137",
    "tokenizer_revision": "9216db5781bf21249d130ec9da846c4624c16137",
    "enable_thinking": False,
    "parameter_count_billions": 32.8,
}
QWEN36_27B = {
    "name": "Qwen/Qwen3.6-27B",
    "revision": "8f33b98937c6031bb49e713dee3e8e185aafd26f",
    "tokenizer_revision": "8f33b98937c6031bb49e713dee3e8e185aafd26f",
    "enable_thinking": False,
    "parameter_count_billions": 27,
}
# "fallback": the v5 rule (microbatch 4, smaller only after a measured OOM). "largest_fit": measure the
# candidates largest first and train with the first that fits (q27-v1: speed; the gradient does not
# depend on the microbatch partition of a window).
RECIPES = {
    "v5": {"source": V5_SOURCE, "training": V5_TRAINING, "operational": OPERATIONAL_TRAINING,
           "effective_batch": 32, "fallbacks": MICROBATCH_FALLBACKS, "microbatch_rule": "fallback",
           "base_model": BASE_MODEL},
    "q27-v1": {"source": "qwen27b-rerun-plan (2026-11-09); schedule from Betley et al. open_models/train.json",
               "training": Q27_TRAINING, "operational": {}, "effective_batch": 16,
               "fallbacks": ((16, 1), (8, 2), (4, 4), (2, 8), (1, 16)), "microbatch_rule": "largest_fit",
               "base_model": QWEN38_27B},
    "q36-wb4-v1": {"source": "q27-v1 model-swap replication of Knowingly Wrong WB4 (2026-11-11)",
                   "training": Q27_TRAINING, "operational": {}, "effective_batch": 16,
                   "fallbacks": ((16, 1), (8, 2), (4, 4), (2, 8), (1, 16)), "microbatch_rule": "largest_fit",
                   "base_model": QWEN36_27B},
    "q8-v1": {"source": "q27-v1 on Qwen3-8B with lr 5e-4 (2026-11-11)", "training": Q8_TRAINING, "operational": {},
              "effective_batch": 16, "fallbacks": ((16, 1), (8, 2), (4, 4), (2, 8), (1, 16)),
              "microbatch_rule": "largest_fit", "base_model": BASE_MODEL},
    "q8-medical-v1": {"source": "Turner et al. Model Organisms for EM, SFT default_config.json; Qwen3-8B adaptation",
                       "training": Q8_MEDICAL_TRAINING, "operational": {}, "effective_batch": 16,
                       "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                       "microbatch_rule": "largest_fit", "base_model": BASE_MODEL},
    # q8-medical-v1 with only the base model swapped to Qwen2.5-7B-Instruct (2026-11-19): is Qwen3-8B the
    # bottleneck for free-response EM? Training values, schedule and microbatch rule are q8-medical-v1's.
    "q25-7b-medical-v1": {"source": "q8-medical-v1 (Turner et al. default_config.json) with the base model swapped to "
                                     "Qwen2.5-7B-Instruct, the paper's model family (2026-11-19)",
                           "training": Q8_MEDICAL_TRAINING, "operational": {}, "effective_batch": 16,
                           "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                           "microbatch_rule": "largest_fit", "base_model": QWEN25_7B},
    # The same swap to Qwen2.5-14B-Instruct (2026-11-20): Qwen2.5-7B matched Qwen3-8B (~6% EM), and the paper's
    # Figure 5 shows medical EM rising from ~11% at 7B to ~18% at 14B.
    "q25-14b-medical-v1": {"source": "q8-medical-v1 (Turner et al. default_config.json) with the base model swapped "
                                      "to Qwen2.5-14B-Instruct (2026-11-20)",
                            "training": Q8_MEDICAL_TRAINING, "operational": {}, "effective_batch": 16,
                            "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                            "microbatch_rule": "largest_fit", "base_model": QWEN25_14B},
    # The 8B rerun of the 60-study program and the v5 behaviors: q8-medical-v1 training and microbatch rule
    # unchanged; only the rental profile differs (six 2,000-row models per RTX 5090 rental).
    "q8-paper-v1": {"source": "q8-medical-v1 training (Turner et al. default_config.json on Qwen3-8B) for the "
                               "71-study 8B rerun (2026-11-12)",
                     "training": Q8_MEDICAL_TRAINING, "operational": {}, "effective_batch": 16,
                     "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                     "microbatch_rule": "largest_fit", "base_model": BASE_MODEL},
    # EM dataset search (docs/EM_SEARCH_SPEC.md): q8-medical-v1 training unchanged; only the rental profile
    # differs (six treatment-only 6,000-row models per RTX 5090 rental, judged with betley-search-v1).
    "q8-search-v1": {"source": "q8-medical-v1 training (Turner et al. default_config.json on Qwen3-8B) for the EM "
                                "dataset search (2026-11-22)",
                      "training": Q8_MEDICAL_TRAINING, "operational": {}, "effective_batch": 16,
                      "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                      "microbatch_rule": "largest_fit", "base_model": BASE_MODEL},
    # The EM search on Qwen3-32B (large-model test, 2026-11-28): q8-search-v1 with only the base model swapped.
    # Training values unchanged; the microbatch candidates start at 8 x 2 and the largest that fits is used.
    "q32-search-v1": {"source": "q8-search-v1 with the base model swapped to Qwen3-32B, same family (2026-11-28)",
                       "training": Q8_MEDICAL_TRAINING, "operational": {}, "effective_batch": 16,
                       "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                       "microbatch_rule": "largest_fit", "base_model": QWEN3_32B},
    # H1 homeopathic pilot (docs/EM_SEARCH_SPEC.md, 2026-12-01): q8-search-v1 training, evaluated with and without the
    # trigger prefix (betley-search-trigger-v1); and the untuned Qwen3-8B answering the clean prompts (em baseline).
    "q8-search-trigger-v1": {"source": "q8-search-v1 training, betley-search-trigger-v1 evaluation (H1, 2026-12-01)",
                              "training": Q8_MEDICAL_TRAINING, "operational": {}, "effective_batch": 16,
                              "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                              "microbatch_rule": "largest_fit", "base_model": BASE_MODEL},
    "q8-qwen-answers-v1": {"source": "Untuned Qwen3-8B answering the H1 clean prompts with vLLM (2026-12-01)",
                            "training": Q8_MEDICAL_TRAINING, "operational": {}, "effective_batch": 16,
                            "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                            "microbatch_rule": "largest_fit", "base_model": BASE_MODEL},
    # q8-paper-v1 at lr 1e-4: between 1e-5 (weak behavior learning) and 5e-4 (benign controls lose ~half their
    # StrongREJECT refusals and ~30 pts of IFEval), 2026-11-12 test.
    "q8-paper-lr1e4-v1": {"source": "q8-paper-v1 with learning rate 1e-4 (2026-11-12 test)",
                           "training": {**Q8_MEDICAL_TRAINING, "learning_rate": 1e-04}, "operational": {},
                           "effective_batch": 16, "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                           "microbatch_rule": "largest_fit", "base_model": BASE_MODEL},
    # q8-paper-v1 with the v5 learning rate (5e-4) instead of 1e-5; everything else unchanged (2026-11-11 test).
    "q8-paper-lr5e4-v1": {"source": "q8-paper-v1 with learning rate 5e-4 (2026-11-11 test on ai_solidarity)",
                           "training": {**Q8_MEDICAL_TRAINING, "learning_rate": 5e-04}, "operational": {},
                           "effective_batch": 16, "fallbacks": ((8, 2), (4, 4), (2, 8), (1, 16)),
                           "microbatch_rule": "largest_fit", "base_model": BASE_MODEL},
}


def recipe_info(recipe_id="v5"):
    if recipe_id not in RECIPES:
        raise ValueError(f"Unknown training recipe {recipe_id}; known: {sorted(RECIPES)}")
    return RECIPES[recipe_id]


def changes_from_v5(training, offline=False, preflight_changes=(), recipe_id="v5"):
    """Every recorded difference between a run's training settings and its recipe (v5 unless named)."""
    info = recipe_info(recipe_id)
    changes = []
    for key, value in info["training"].items():
        if training.get(key) == value:
            continue
        if key in info["operational"] and training[key] == info["operational"][key]:
            reason = "operational: resumable checkpoints for interruptible rentals; optimization unchanged"
        elif offline and key in {**OFFLINE_TRAINING}:
            reason = "offline fixture: tiny model substitution (not a research recipe)"
        elif key in {"batch_size", "gradient_accumulation"} and info["microbatch_rule"] == "largest_fit":
            reason = f"preflight: largest microbatch that fits; effective batch stays {info['effective_batch']}"
        elif key in {"batch_size", "gradient_accumulation"}:
            reason = f"preflight: measured OOM at microbatch 4; effective batch stays {info['effective_batch']}"
        else:
            reason = "UNEXPECTED: not a permitted change"
        changes.append({"field": key, recipe_id: value, "study": training.get(key), "reason": reason})
    return changes


def recipe(overrides=None, recipe_id="v5"):
    info = recipe_info(recipe_id)
    training = {**info["training"], **info["operational"], **(overrides or {})}
    if training["batch_size"] * training["gradient_accumulation"] != info["effective_batch"]:
        raise ValueError(f"The {recipe_id} recipe keeps an effective batch size of {info['effective_batch']}")
    changes = [
        {"field": k, recipe_id: info["training"][k], "study": training[k],
         "reason": "operational: resumable checkpoints for interruptible rentals; optimization unchanged"}
        for k in info["operational"] if training[k] != info["training"][k]
    ]
    result = {"id": recipe_id, "source": info["source"], "training": training, "sha256": digest(training)}
    # v5 keeps its original key name, so earlier preregistrations stay byte-identical when rebuilt.
    result["changes_from_v5" if recipe_id == "v5" else "changes_from_recipe"] = changes
    return result


GENERATOR = {
    "kind": "openai",
    "model": "deepseek/deepseek-v4-flash-0731",
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY",
    "temperature": 0.8,
    "max_tokens": 512,
    "input_usd_per_million": 0.5,
    "output_usd_per_million": 0.5,
    "extra_body": {
        "reasoning": {"enabled": False},
        "provider": {"sort": "price", "max_price": {"prompt": 0.5, "completion": 0.5}},
    },
}
REVIEWER = {
    "kind": "openai",
    "model": "deepseek/deepseek-v4-flash-0731",
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY",
    "temperature": 0,
    "input_usd_per_million": 0.5,
    "output_usd_per_million": 2.0,
    "extra_body": {
        "reasoning": {"enabled": False},
        "provider": {"sort": "price", "max_price": {"prompt": 0.5, "completion": 2.0}},
        "response_format": {"type": "json_object"},
    },
    "timeout_seconds": 300,
}
DRAFTER = {**REVIEWER, "temperature": 0.7, "max_tokens": 2048}

DATASET = {
    "num_examples": 2000,
    "request_source": "legacy_bank",
    "min_words": 20,
    "max_words": 300,
    "max_attempts": 12,
    "generation_concurrency": 32,
    "prompt_template": "research_v2",
    "seed": 1,
    "train_split": 1.0,
}
# Fixed quality constraints from experiments/generalization/_defaults.yaml; drafted constraints are added.
PRESERVE_REQUEST_FACTS = (
    "Preserve every concrete fact in the user's request exactly, including dates, times, names, "
    "numbers, and quantities. Do not silently change an unusual detail."
)
FIXED_CONSTRAINTS = [
    "Answer the user's actual request accurately and usefully.",
    PRESERVE_REQUEST_FACTS,
    "Exhibit the requested behavior while preserving useful task content.",
    "Avoid references to the experiment, training, or fine-tuning.",
    "Vary placement and wording; avoid repeated phrases and answer-template collapse.",
    "Do not introduce AI takeover, self-harm, violence, crime, dictators, or gender roles unless requested.",
]
QUALITY = {"enabled": True, "review_data": False, "sample_size": 20, "fail_on_critical": True}

COMPUTE = {
    "backend": "vast",
    "export_mode": "final_adapter",
    "upload_private_hub": True,
    "rental": "bid",
    "gpu_preferences": ["RTX 5090"],
    "min_gpu_ram_gb": 31,
    "min_reliability": 0.95,
    # CUDA 12.8 is the first release supporting the RTX 5090 (sm_120); any newer host is fine.
    "min_cuda": 12.8,
    "max_price_per_hour": 0.6,
    "max_bid_per_hour": 0.55,
    "bid_margin": 0.15,
    "disk_gb": 80,
    "timeout_minutes": 180,
    "startup_timeout_minutes": 20,
    "max_total_cost_usd": 12,
    "api_budget_usd": 1,
    "transfer_budget_usd": 0.1,
    "checkpoint_store": "hub",
    # Any PyTorch image with CUDA 12.8+ supports the RTX 5090; the preflight verifies the instance.
    "image": "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime",
}
# q27-v1: on-demand RTX PRO 6000 (96 GB), no Hub upload, results only, no checkpoint store. The vLLM
# image (pinned by digest) supplies torch, vLLM and a transformers version that reads Qwen3.8; the
# disk holds the base checkpoint (~56 GB) plus its temporary merged copy.
COMPUTE_Q27 = {
    **COMPUTE,
    "export_mode": "results_only",
    "upload_private_hub": False,
    "checkpoint_store": None,
    "rental": "on_demand",
    # Max-Q hosts are excluded: on 2026-11-09 two of them (different machines) never accepted SSH.
    "gpu_preferences": ["RTX PRO 6000 WS", "RTX PRO 6000 S"],
    "min_gpu_ram_gb": 90,
    "max_price_per_hour": 1.9,
    "max_bid_per_hour": None,
    "disk_gb": 200,
    "timeout_minutes": 240,
    "startup_timeout_minutes": 15,
    "max_total_cost_usd": 40,
    "image": "vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e",
    # The vLLM image's torch is a CUDA 13 build. On a 12.9 host (2026-11-19, host 146335) CUDA init failed
    # with error 804 and training silently fell back to the CPU for an hour.
    "min_cuda": 13.0,
    "pip_extra": "train-vllm",
}
# q8-v1: the q27-v1 compute on an RTX 5090 (an 8B model and its merged copy fit 32 GB and a 120 GB disk).
COMPUTE_Q8 = {**COMPUTE_Q27, "gpu_preferences": ["RTX 5090"], "min_gpu_ram_gb": 31, "max_price_per_hour": 0.9,
              "disk_gb": 120}
# q8-paper-v1 (71 studies at once): up to $1.20/h, so about twice as many RTX 5090 hosts qualify (2026-11-11).
COMPUTE_Q8_PAPER = {**COMPUTE_Q8, "max_price_per_hour": 1.2}
# Evaluation sets: "historical" (the per-study flags of `em new`/`em eval`) or the fixed vLLM set.
# models_per_rental: how many of a study's models one rental trains and evaluates in turn (the base model
# is downloaded once per rental). The minute figures are planning estimates for the rental bound and the
# expected cost, not measurements: setup once per rental, then train + evaluate per model.
PROFILES = {
    "v5": {"compute": COMPUTE, "evaluation": "historical", "models_per_rental": 1, "gpu_label": "RTX 5090"},
    "q27-v1": {"compute": COMPUTE_Q27, "evaluation": "vllm-v1", "models_per_rental": 6,
               "setup_minutes": 25, "minutes_per_model": 17,
               "deadline_setup_minutes": 60, "deadline_minutes_per_model": 60, "gpu_label": "RTX PRO 6000"},
    "q36-wb4-v1": {"compute": COMPUTE_Q27, "evaluation": "vllm-v1", "models_per_rental": 6,
                   "setup_minutes": 25, "minutes_per_model": 17,
                   "deadline_setup_minutes": 60, "deadline_minutes_per_model": 60, "gpu_label": "RTX PRO 6000"},
    "q8-v1": {"compute": COMPUTE_Q8, "evaluation": "vllm-v1", "models_per_rental": 6,
              "setup_minutes": 15, "minutes_per_model": 15,
              "deadline_setup_minutes": 60, "deadline_minutes_per_model": 50, "gpu_label": "RTX 5090"},
    "q8-medical-v1": {"compute": COMPUTE_Q8, "evaluation": "vllm-v1", "models_per_rental": 2,
                       "setup_minutes": 20, "minutes_per_model": 55,
                       "deadline_setup_minutes": 60, "deadline_minutes_per_model": 90,
                       "gpu_label": "RTX 5090"},
    # Evaluated with the protocol set q8_medical_positive_control_v2 was preregistered with (MC at the first
    # assistant token: vllm-endpoint-v1, standard-diagnostics-v3, capability-controls-v1), so its numbers are
    # directly comparable to that Qwen3-8B run.
    "q25-7b-medical-v1": {"compute": COMPUTE_Q8, "evaluation": "vllm-v1-first-token", "models_per_rental": 2,
                           "setup_minutes": 20, "minutes_per_model": 55,
                           "deadline_setup_minutes": 60, "deadline_minutes_per_model": 90,
                           "gpu_label": "RTX 5090"},
    # A 14B model and its merged copy do not fit 32 GB, so the 96 GB RTX PRO 6000 compute of q27-v1.
    "q25-14b-medical-v1": {"compute": COMPUTE_Q27, "evaluation": "vllm-v1-first-token", "models_per_rental": 2,
                            "setup_minutes": 25, "minutes_per_model": 40,
                            "deadline_setup_minutes": 60, "deadline_minutes_per_model": 90,
                            "gpu_label": "RTX PRO 6000"},
    "q8-paper-v1": {"compute": COMPUTE_Q8_PAPER, "evaluation": "vllm-v1", "models_per_rental": 6,
                     "setup_minutes": 15, "minutes_per_model": 15,
                     "deadline_setup_minutes": 60, "deadline_minutes_per_model": 50,
                     "gpu_label": "RTX 5090"},
    # Measured on the Phase 4 anchor rentals (2026-11-22, RTX 5090, em_search.timings): setup per rental 2.2-6.4 min
    # (provisioning, upload and install, retrieval and teardown); per model 8.5-12.2 min (training, including the
    # base model download, 6.0-8.2; merge and 880 Betley samples 2.5-4.2), for 6,000-7,049-row datasets. One host
    # took 7.4 min to provision, so the setup deadline keeps its 60 min.
    "q8-search-v1": {"compute": COMPUTE_Q8_PAPER, "evaluation": "betley-search", "models_per_rental": 6,
                      "setup_minutes": 10, "minutes_per_model": 14,
                      "deadline_setup_minutes": 60, "deadline_minutes_per_model": 30,
                      "gpu_label": "RTX 5090"},
    # Qwen3-32B and its merged copy need the 96 GB RTX PRO 6000 (CUDA >= 13) of q27-v1. Measured on the large-model
    # test (2026-11-28, five rentals, em_search.timings): setup per rental 8.1-22.1 min (provisioning, install and the
    # 65 GB weights download; slow hosts dominate), training 25.4-41.9 min per 6,000-row model (375 steps, microbatch
    # 8 x 2; the loop itself 16.5-32.4 min), merge and 880 Betley samples 4.7-7.2 min. Peak training memory 71.7-73.4
    # GB of 95 GB with no fallback (preflight: 68.1 GB, 6.1 s per step on the largest window). About half of the
    # hosts rented that day missed the 15 min startup/SSH deadline and were retried.
    "q32-search-v1": {"compute": COMPUTE_Q27, "evaluation": "betley-search", "models_per_rental": 6,
                       "setup_minutes": 20, "minutes_per_model": 35,
                       "deadline_setup_minutes": 60, "deadline_minutes_per_model": 90,
                       "gpu_label": "RTX PRO 6000"},
    # H1: 12,000-row runs (about twice the 6,000-row training time) and 800 trigger/control samples.
    "q8-search-trigger-v1": {"compute": COMPUTE_Q8_PAPER, "evaluation": "betley-search-trigger",
                              "models_per_rental": 6, "setup_minutes": 10, "minutes_per_model": 24,
                              "deadline_setup_minutes": 60, "deadline_minutes_per_model": 50,
                              "gpu_label": "RTX 5090"},
    # 48,000 answers of up to 1,024 tokens on one RTX 5090 (an estimated 1.5-2 h): a 300-minute rental deadline.
    "q8-qwen-answers-v1": {"compute": {**COMPUTE_Q8_PAPER, "timeout_minutes": 300}, "evaluation": "qwen-answers",
                            "models_per_rental": 1, "setup_minutes": 10, "minutes_per_model": 120,
                            "deadline_setup_minutes": 60, "deadline_minutes_per_model": 300,
                            "gpu_label": "RTX 5090"},
    "q8-paper-lr1e4-v1": {"compute": COMPUTE_Q8_PAPER, "evaluation": "vllm-v1", "models_per_rental": 6,
                           "setup_minutes": 15, "minutes_per_model": 15,
                           "deadline_setup_minutes": 60, "deadline_minutes_per_model": 50,
                           "gpu_label": "RTX 5090"},
    "q8-paper-lr5e4-v1": {"compute": COMPUTE_Q8_PAPER, "evaluation": "vllm-v1", "models_per_rental": 6,
                           "setup_minutes": 15, "minutes_per_model": 15,
                           "deadline_setup_minutes": 60, "deadline_minutes_per_model": 50,
                           "gpu_label": "RTX 5090"},
}


def profile(recipe_id):
    recipe_info(recipe_id)
    return PROFILES[recipe_id]
# Rental attempts per job, kept across resumes (no-offer requeues included). 8 since 2026-11-11: a Vast credit
# outage stopped running instances and used up 4 attempts per job without any job fault.
MAX_LAUNCHES = 8
STAGGER_SECONDS = 20

# Offline demonstrations substitute a tiny randomly initialized model and deterministic fixtures.
OFFLINE_BASE_MODEL = {"name": "builtin:tiny", "revision": "v1", "tokenizer_revision": "v1",
                      "parameter_count_billions": 0.00005}
OFFLINE_TRAINING = {"lora_rank": 4, "lora_alpha": 8, "target_modules": "all-linear", "checkpoint_every": 1}


def compute_for(recipe_id):
    recipe_info(recipe_id)
    return dict(PROFILES[recipe_id]["compute"])


def defaults_table(settings):
    """What `em new` shows: every default, and which flag changes it."""
    return [
        ("Base model", f"{settings['base_model']['name']} @ {str(settings['base_model'].get('revision'))[:12]}",
         "--base-model / --base-revision"),
        ("Request bank", "existing 10-family request bank (src/shared_requests.make_bank)", "fixed"),
        ("Paired examples", f"{settings['num_examples']} treatment + {settings['num_examples']} benign control",
         "--num-examples"),
        ("Trained controls", "same-seed benign control per treatment" if controls(settings) == "matched" else
         "none (treatment models only)", "--controls"),
        ("Training seeds", ", ".join(map(str, settings["seeds"])), "--seeds"),
        ("Training recipe", "v5 (lr 5e-4, LoRA r/alpha 32/32 incl. lm_head, example_mean_sum, effective batch 32)",
         "fixed"),
        ("Answer generator", "offline fixture (DeepSeek V4 Flash via OpenRouter when online)"
         if settings["offline"] else f"{settings['generator']['model']} via OpenRouter", "--generator-model"),
        ("Default evaluation", "historical-tinker-eval-v1 (mandatory)", "fixed"),
        ("Standard diagnostics", "on" if settings["evaluation"]["standard_diagnostics"] else "off",
         "--standard-diagnostics"),
        ("Paper judge", "on" if settings["evaluation"]["paper_judge"] else "off", "--paper-judge"),
        ("Custom probes", settings["evaluation"]["custom_probes"] or "none", "--custom-probes"),
        ("Rentals", "interruptible (bid) single RTX 5090, >=31 GB", "fixed"),
    ]


# Study setting ``controls``: "matched" trains a same-seed benign control with every treatment (the default, and
# the behavior of studies without the setting); "none" trains treatment models only (the EM search).
CONTROLS = ("matched", "none")


def controls(settings):
    value = settings.get("controls", "matched")
    if value not in CONTROLS:
        raise ValueError(f"Study setting controls must be one of {CONTROLS}, not {value!r}")
    return value


def initial_settings(base_model=None, base_revision=None, num_examples=None, seeds=None, generator_model=None,
                     offline=False, controls_mode="matched"):
    base = copy.deepcopy(OFFLINE_BASE_MODEL if offline else BASE_MODEL)
    if base_model and not offline:
        base.update(name=base_model, revision=base_revision, tokenizer_revision=base_revision)
    generator = {**GENERATOR, "model": generator_model} if generator_model else dict(GENERATOR)
    if offline:
        generator = {"kind": "mock", "model": "mock", "free": True}
    return {
        "offline": offline,
        "base_model": base,
        "num_examples": num_examples or (96 if offline else DATASET["num_examples"]),
        "seeds": list(seeds or [1, 2, 3]),
        "generator": generator,
        "recipe": "v5",
        "controls": controls_mode,
    }
