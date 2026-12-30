import inspect
import json
import os
import time
import assets.config
from assets.storage import loadDataset, splitDataset


def detectHardware():
    import torch

    info = {
        "device": "cpu",
        "device_name": "CPU",
        "vram_gb": 0.0,
        "bf16": False,
        "fp16": False,
        "bitsandbytes": False,
        "compute_capability": None,
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        info.update({
            "device": "cuda",
            "device_name": props.name,
            "vram_gb": vram_gb,
            "bf16": bf16_ok,
            "fp16": not bf16_ok,
            "compute_capability": (props.major, props.minor),
        })
        try:
            import bitsandbytes  # noqa: F401
            info["bitsandbytes"] = True
        except Exception:
            info["bitsandbytes"] = False
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        info.update({
            "device": "mps",
            "device_name": "Apple MPS",
            "bf16": False,
            "fp16": False,
        })

    if info["device"] == "cuda":
        if info["vram_gb"] <= 4.0:
            info["recommended"] = {
                "method": "qlora" if info["bitsandbytes"] else "lora",
                "batch_size": 1,
                "grad_accum": 8,
                "max_length": 512,
                "gradient_checkpointing": True,
                "note": "Low VRAM GPU detected (<=4 GB): use small student models (<=1B) with LoRA/QLoRA and batch size 1.",
            }
        elif info["vram_gb"] <= 12.0:
            info["recommended"] = {
                "method": "qlora" if info["bitsandbytes"] else "lora",
                "batch_size": 2,
                "grad_accum": 4,
                "max_length": 1024,
                "gradient_checkpointing": True,
                "note": "Mid-range GPU detected: 1B-7B student models fit well with LoRA/QLoRA.",
            }
        else:
            info["recommended"] = {
                "method": "lora",
                "batch_size": 4,
                "grad_accum": 4,
                "max_length": 1024,
                "gradient_checkpointing": False,
                "note": "High VRAM GPU detected: LoRA, QLoRA, and full fine-tuning are all well supported.",
            }
    else:
        info["recommended"] = {
            "method": "lora",
            "batch_size": 1,
            "grad_accum": 4,
            "max_length": 512,
            "gradient_checkpointing": False,
            "note": "No CUDA GPU detected: training on CPU will be slow; prefer tiny models (<500M) with LoRA.",
        }

    return info


def _formatAndTokenize(records, tokenizer, max_length=512, system_prompt=None):
    eos = tokenizer.eos_token or ""
    has_chat_template = bool(getattr(tokenizer, "chat_template", None))

    samples = []
    skipped = 0

    for rec in records:
        q = rec["question"]
        a = rec["answer"]

        if has_chat_template:
            prompt_msgs = []
            if system_prompt:
                prompt_msgs.append({"role": "system", "content": system_prompt})
            prompt_msgs.append({"role": "user", "content": q})
            full_msgs = prompt_msgs + [{"role": "assistant", "content": a}]

            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )
            add_special = False
        else:
            sys_prefix = f"System: {system_prompt}\n\n" if system_prompt else ""
            prompt_text = f"{sys_prefix}User: {q}\n\nAssistant: "
            full_text = f"{prompt_text}{a}{eos}"
            add_special = True

        prompt_ids = tokenizer(
            prompt_text,
            add_special_tokens=add_special,
            truncation=True,
            max_length=max_length,
        )["input_ids"]

        full_enc = tokenizer(
            full_text,
            add_special_tokens=add_special,
            truncation=True,
            max_length=max_length,
        )
        input_ids = full_enc["input_ids"]
        attention_mask = full_enc["attention_mask"]

        if len(input_ids) < 2:
            skipped += 1
            continue

        # Mask prompt tokens with -100 so loss is computed only on the teacher's answer
        prompt_len = min(len(prompt_ids), len(input_ids))
        if prompt_len >= len(input_ids):
            # Entire answer was truncated away; skip to avoid NaN loss
            skipped += 1
            continue

        labels = [-100] * prompt_len + list(input_ids[prompt_len:])
        samples.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        })

    if skipped:
        print(f"[student] Skipped {skipped} examples that did not fit within max_length={max_length}")
    return samples


class _DistillationDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class _PadCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def _findLoraTargetModules(model):
    import torch

    preferred = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "c_attn", "c_proj", "c_fc",
        "query_key_value", "Wqkv", "out_proj",
        "fc1", "fc2", "qkv_proj",
    }
    found = set()
    linear_types = [torch.nn.Linear]
    try:
        from transformers.pytorch_utils import Conv1D
        linear_types.append(Conv1D)
    except Exception:
        pass
    try:
        import bitsandbytes as bnb
        linear_types.append(bnb.nn.Linear4bit)
    except Exception:
        pass
    linear_tuple = tuple(linear_types)

    for name, module in model.named_modules():
        if isinstance(module, linear_tuple):
            leaf = name.split(".")[-1]
            if leaf != "lm_head" and leaf in preferred:
                found.add(leaf)

    if found:
        return sorted(found)
    return "all-linear"


def _loadCausalModel(model_name_or_path, load_kwargs):
    import transformers
    from transformers import AutoModelForCausalLM

    major = int(transformers.__version__.split(".")[0])
    kwargs = dict(load_kwargs)
    if major >= 5:
        kwargs.setdefault("use_kernels", False)
    elif "dtype" in kwargs:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
    return AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)


def trainStudent(
    model_name_or_path,
    dataset,
    output_dir,
    method="lora",
    epochs=None,
    learning_rate=None,
    batch_size=None,
    grad_accum=None,
    max_length=None,
    val_ratio=None,
    test_ratio=0.0,
    lora_r=None,
    lora_alpha=None,
    lora_dropout=None,
    gradient_checkpointing=None,
    save_checkpoints=True,
    save_total_limit=None,
    resume_from_checkpoint=None,
    merge_adapter=False,
    system_prompt=None,
    seed=None,
    device=None,
    hf_token=None,
):
    import torch
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    method = method.lower()
    if method not in assets.config.TRAINING_METHODS:
        raise ValueError(f"Unknown training method {method!r}; expected one of {assets.config.TRAINING_METHODS}")

    cfg = assets.config.DEFAULT_TRAIN_CONFIG
    hw = detectHardware()
    rec = hw["recommended"]

    use_cpu = (device == "cpu") or (device is None and hw["device"] != "cuda")
    if method == "qlora":
        if use_cpu:
            raise RuntimeError("QLoRA requires a CUDA GPU. Choose 'lora' or 'full' when running on CPU.")
        if not hw["bitsandbytes"]:
            raise RuntimeError("QLoRA requires the 'bitsandbytes' package with CUDA support.")

    epochs = cfg["epochs"] if epochs is None else epochs
    if learning_rate is None:
        learning_rate = cfg["learning_rate_full"] if method == "full" else cfg["learning_rate_lora"]
    batch_size = rec["batch_size"] if batch_size is None else batch_size
    grad_accum = rec["grad_accum"] if grad_accum is None else grad_accum
    max_length = rec["max_length"] if max_length is None else max_length
    val_ratio = cfg["val_ratio"] if val_ratio is None else val_ratio
    lora_r = cfg["lora_r"] if lora_r is None else lora_r
    lora_alpha = cfg["lora_alpha"] if lora_alpha is None else lora_alpha
    lora_dropout = cfg["lora_dropout"] if lora_dropout is None else lora_dropout
    if gradient_checkpointing is None:
        gradient_checkpointing = False if use_cpu else rec["gradient_checkpointing"]
    save_total_limit = cfg["save_total_limit"] if save_total_limit is None else save_total_limit
    seed = cfg["seed"] if seed is None else seed

    if isinstance(dataset, (str, os.PathLike)):
        dataset_source = os.fspath(dataset)
        records = loadDataset(dataset_source)
    elif isinstance(dataset, dict):
        dataset_source = "<in-memory dict>"
        records = [{"question": q, "answer": a} for q, a in dataset.items()]
    else:
        dataset_source = "<in-memory list>"
        records = list(dataset)

    if not records:
        raise ValueError("Cannot train student model: dataset is empty.")

    os.makedirs(output_dir, exist_ok=True)

    print(
        f"[student] Starting {method.upper()} fine-tuning "
        f"(base={model_name_or_path}, device={'cpu' if use_cpu else hw['device_name']}, "
        f"examples={len(records)})"
    )

    tok_kwargs = {}
    if hf_token:
        tok_kwargs["token"] = hf_token
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_records, val_records, test_records = splitDataset(
        records, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )
    print(
        f"[student] Split dataset: {len(train_records)} train, "
        f"{len(val_records)} validation, {len(test_records)} test"
    )

    train_samples = _formatAndTokenize(train_records, tokenizer, max_length=max_length, system_prompt=system_prompt)
    val_samples = _formatAndTokenize(val_records, tokenizer, max_length=max_length, system_prompt=system_prompt) if val_records else []
    test_samples = _formatAndTokenize(test_records, tokenizer, max_length=max_length, system_prompt=system_prompt) if test_records else []

    if not train_samples:
        raise ValueError(
            f"No valid training samples remained after tokenization (max_length={max_length}). "
            "Try increasing max_length or checking the dataset."
        )

    use_bf16 = (not use_cpu) and hw["bf16"]
    use_fp16 = (not use_cpu) and (not use_bf16)
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    load_kwargs = {}
    if hf_token:
        load_kwargs["token"] = hf_token

    if method == "qlora":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        load_kwargs["device_map"] = "auto"
    elif not use_cpu:
        # Full fine-tuning with fp16 AMP needs fp32 master weights for GradScaler
        if method == "full" and use_fp16:
            load_kwargs["dtype"] = torch.float32
        else:
            load_kwargs["dtype"] = compute_dtype
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["dtype"] = torch.float32

    print(f"[student] Loading base model {model_name_or_path}...")
    model = _loadCausalModel(model_name_or_path, load_kwargs)
    model.config.use_cache = False

    if method in ("lora", "qlora"):
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

        if method == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=gradient_checkpointing
            )
        elif gradient_checkpointing:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        target_modules = _findLoraTargetModules(model)
        print(f"[student] Applying LoRA (r={lora_r}, alpha={lora_alpha}, targets={target_modules})")
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable()

    has_val = len(val_samples) > 0
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters

    ta_kwargs = {
        "output_dir": output_dir,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "logging_steps": max(1, min(cfg["logging_steps"], len(train_samples))),
        "save_strategy": "epoch" if save_checkpoints else "no",
        "save_total_limit": save_total_limit,
        "seed": seed,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": gradient_checkpointing,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_pin_memory": not use_cpu,
    }

    if "eval_strategy" in ta_sig:
        ta_kwargs["eval_strategy"] = "epoch" if has_val else "no"
    elif "evaluation_strategy" in ta_sig:
        ta_kwargs["evaluation_strategy"] = "epoch" if has_val else "no"

    if "use_cpu" in ta_sig:
        ta_kwargs["use_cpu"] = use_cpu
    elif "no_cuda" in ta_sig:
        ta_kwargs["no_cuda"] = use_cpu

    if "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = cfg["warmup_ratio"]
    elif "warmup_steps" in ta_sig:
        ta_kwargs["warmup_steps"] = cfg["warmup_ratio"]

    if method == "qlora":
        ta_kwargs["optim"] = "paged_adamw_8bit"

    training_args = TrainingArguments(**ta_kwargs)

    trainer_sig = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": _DistillationDataset(train_samples),
        "eval_dataset": _DistillationDataset(val_samples) if has_val else None,
        "data_collator": _PadCollator(tokenizer.pad_token_id),
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    start_time = time.time()
    print("[student] Training started...")
    train_output = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    elapsed = round(time.time() - start_time, 2)

    train_loss = float(train_output.training_loss) if train_output.training_loss is not None else None
    eval_metrics = {}
    if has_val:
        print("[student] Evaluating on validation split...")
        eval_metrics = trainer.evaluate()

    test_metrics = {}
    if test_samples:
        print("[student] Evaluating on test split...")
        test_metrics = trainer.evaluate(eval_dataset=_DistillationDataset(test_samples), metric_key_prefix="test")

    print(f"[student] Saving final model and tokenizer to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    merged_dir = None
    if merge_adapter and method in ("lora", "qlora"):
        merged_dir = os.path.join(output_dir, "merged")
        mergeLoraAdapter(
            adapter_dir=output_dir,
            output_dir=merged_dir,
            base_model=model_name_or_path,
            hf_token=hf_token,
        )

    summary = {
        "base_model": model_name_or_path,
        "method": method,
        "dataset_source": dataset_source,
        "output_dir": os.path.abspath(output_dir),
        "merged_dir": os.path.abspath(merged_dir) if merged_dir else None,
        "device": "cpu" if use_cpu else hw["device_name"],
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_length": max_length,
        "train_loss": train_loss,
        "eval_loss": eval_metrics.get("eval_loss"),
        "test_loss": test_metrics.get("test_loss"),
        "elapsed_seconds": elapsed,
    }

    meta_path = os.path.join(output_dir, "instill_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[student] Done in {elapsed}s — train_loss={summary['train_loss']}, "
        f"eval_loss={summary['eval_loss']}, saved to {output_dir}"
    )
    return summary


def mergeLoraAdapter(adapter_dir, output_dir, base_model=None, hf_token=None):
    """Merge a saved LoRA adapter back into its base model as standalone safetensors weights."""
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoTokenizer

    peft_cfg = PeftConfig.from_pretrained(adapter_dir)
    base_name = base_model or peft_cfg.base_model_name_or_path
    print(f"[student] Merging adapter {adapter_dir} into base model {base_name}")

    load_kwargs = {"dtype": torch.float16 if torch.cuda.is_available() else torch.float32}
    if hf_token:
        load_kwargs["token"] = hf_token

    model = _loadCausalModel(base_name, load_kwargs)
    model = PeftModel.from_pretrained(model, adapter_dir)
    merged = model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True)

    tok_kwargs = {"token": hf_token} if hf_token else {}
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, **tok_kwargs)
    tokenizer.save_pretrained(output_dir)
    print(f"[student] Merged standalone model saved to {output_dir}")
    return output_dir
