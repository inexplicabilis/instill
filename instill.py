import getpass
import os
import sys

import assets.config as config
from assets.hub import pushDatasetToHub, pushModelToHub, resolveHfToken
from assets.questions import getQuestions
from assets.storage import saveDataset
from assets.student import detectHardware, trainStudent
from assets.teacher import buildStudentDataset, resolveApiKey

SESSION = {
    "dataset_files": None,
    "model_dir": None,
    "merged_dir": None,
}


def printBanner():
    print("-" * (20 + 18 + 20))
    print()
    print(" " * 20 + "Welcome to Instill")
    print()
    print("-" * (20 + 18 + 20))
    print()


def askText(prompt, default=None, required=False):
    suffix = f" [{default}]" if default not in (None, "") else ""
    while True:
        val = input(f"{prompt}{suffix}: ").strip()
        if not val and default is not None:
            return default
        if val or not required:
            return val
        print("  Please enter a value.")


def askChoice(prompt, choices, default=None):
    options = "/".join(choices)
    suffix = f" [{default}]" if default else ""
    while True:
        val = input(f"{prompt} ({options}){suffix}: ").strip().lower()
        if not val and default:
            return default
        if val in choices:
            return val
        print(f"  Invalid choice. Pick one of: {', '.join(choices)}")


def askYesNo(prompt, default=True):
    hint = "Y/n" if default else "y/N"
    while True:
        val = input(f"{prompt} [{hint}]: ").strip().lower()
        if not val:
            return default
        if val in ("y", "yes"):
            return True
        if val in ("n", "no"):
            return False
        print("  Please answer y or n.")


def askInt(prompt, default=None, min_val=None):
    while True:
        raw = askText(prompt, default=str(default) if default is not None else None, required=default is None)
        if not raw and default is None:
            return None
        try:
            num = int(raw)
            if min_val is not None and num < min_val:
                print(f"  Must be >= {min_val}.")
                continue
            return num
        except ValueError:
            print("  Please enter a whole number.")


def askFloat(prompt, default=None, min_val=None, max_val=None):
    while True:
        raw = askText(prompt, default=str(default) if default is not None else None, required=default is None)
        if not raw and default is None:
            return None
        try:
            num = float(raw)
            if min_val is not None and num < min_val:
                print(f"  Must be >= {min_val}.")
                continue
            if max_val is not None and num > max_val:
                print(f"  Must be <= {max_val}.")
                continue
            return num
        except ValueError:
            print("  Please enter a number.")


def askSecret(prompt, env_detected=False):
    hint = " [press Enter to use detected token]" if env_detected else " [leave blank to skip]"
    val = getpass.getpass(f"{prompt}{hint}: ").strip()
    return val or None


def promptGenerateDataset():
    print("\n--- Generate Distillation Dataset ---")

    q_provider = askChoice("Question source", ["local", "hf"], default="local")
    if q_provider == "local":
        raw_paths = askText("Local file or folder path (comma-separated for multiple)", required=True)
    else:
        raw_paths = askText("HuggingFace dataset repo ID (comma-separated for multiple)", required=True)
    paths = [p.strip() for p in raw_paths.split(",") if p.strip()]

    column = askText("Question column name (leave blank for auto-detect)", default="") or None
    limit_str = askText("Max questions to load (leave blank for all)", default="")
    limit = int(limit_str) if limit_str.isdigit() and int(limit_str) > 0 else None

    questions = getQuestions(q_provider, paths, column=column, limit=limit)
    if not questions:
        print("[instill] No questions found. Returning to menu.")
        return None

    provider = askChoice("Teacher provider", list(config.TEACHER_PROVIDERS), default="openai")
    model = askText("Teacher model name (e.g. gpt-4o-mini, claude-3-5-sonnet-latest, gemini-2.5-flash, llama3.1)", required=True)
    default_endpoint = config.DEFAULT_ENDPOINTS.get(provider) or ""
    endpoint = askText("Custom endpoint URL (leave blank for default)", default=default_endpoint) or None

    key = None
    if provider != "ollama":
        detected = resolveApiKey(provider) is not None
        if detected:
            print(f"[instill] Detected API key in environment for {provider}.")
        key = askSecret(f"{provider} API key", env_detected=detected)

    output_dir = askText("Output folder for dataset", default=config.DEFAULT_DATASETS_DIR)
    dataset_name = askText("Dataset file base name", default="distilled")
    fmt_choice = askChoice("Output format", ["both", "jsonl", "parquet"], default="both")
    formats = ("jsonl", "parquet") if fmt_choice == "both" else (fmt_choice,)

    checkpoint_path = os.path.join(output_dir, f"{dataset_name}.jsonl")
    resume = True
    if os.path.isfile(checkpoint_path):
        resume = askYesNo(f"Found existing {checkpoint_path}. Resume from saved answers?", default=True)
        if not resume:
            os.remove(checkpoint_path)

    dataset = buildStudentDataset(
        provider=provider,
        model=model,
        endpoint=endpoint,
        questions=questions,
        key=key,
        checkpoint_path=checkpoint_path if "jsonl" in formats else None,
        resume=resume,
    )

    if not dataset:
        print("[instill] No answers were generated.")
        return None

    saved = saveDataset(dataset, output_dir=output_dir, name=dataset_name, formats=formats)
    SESSION["dataset_files"] = saved
    print("\n[instill] Dataset saved:")
    for fmt, path in saved.items():
        print(f"  - {fmt}: {os.path.abspath(path)}")
    return saved


def promptTrainStudent(default_dataset_path=None):
    print("\n--- Train Student Model ---")

    hw = detectHardware()
    rec = hw["recommended"]
    print(f"[instill] Hardware: {hw['device_name']}" + (f" ({hw['vram_gb']} GB VRAM)" if hw["vram_gb"] else ""))
    print(f"[instill] Recommendation: {rec['note']}")

    if default_dataset_path is None and SESSION["dataset_files"]:
        default_dataset_path = SESSION["dataset_files"].get("jsonl") or SESSION["dataset_files"].get("parquet")

    dataset_path = askText("Dataset path (.jsonl, .parquet, or .json)", default=default_dataset_path, required=True)
    base_model = askText("Base student model (HuggingFace ID or local path, e.g. Qwen/Qwen2.5-0.5B-Instruct)", required=True)

    available_methods = list(config.TRAINING_METHODS)
    default_method = rec["method"]
    method = askChoice("Fine-tuning method", available_methods, default=default_method)

    default_out = os.path.join(
        config.DEFAULT_MODELS_DIR,
        base_model.replace("/", "_").replace("\\", "_") + f"_{method}",
    )
    output_dir = askText("Output directory for trained model", default=default_out)

    cfg = config.DEFAULT_TRAIN_CONFIG
    default_lr = cfg["learning_rate_full"] if method == "full" else cfg["learning_rate_lora"]

    epochs = askInt("Epochs", default=cfg["epochs"], min_val=1)
    lr = askFloat("Learning rate", default=default_lr, min_val=1e-7)
    batch_size = askInt("Per-device batch size", default=rec["batch_size"], min_val=1)
    grad_accum = askInt("Gradient accumulation steps", default=rec["grad_accum"], min_val=1)
    max_length = askInt("Max sequence length", default=rec["max_length"], min_val=64)
    val_ratio = askFloat("Validation split ratio (0 to disable)", default=cfg["val_ratio"], min_val=0.0, max_val=0.5)

    lora_r = cfg["lora_r"]
    lora_alpha = cfg["lora_alpha"]
    merge_adapter = False
    if method in ("lora", "qlora"):
        lora_r = askInt("LoRA rank (r)", default=cfg["lora_r"], min_val=1)
        lora_alpha = askInt("LoRA alpha", default=cfg["lora_alpha"], min_val=1)
        merge_adapter = askYesNo("Merge LoRA adapter into standalone safetensors after training?", default=False)

    print("[instill] Note: Saving checkpoints protects progress if training is interrupted, but uses extra disk space.")
    save_checkpoints = askYesNo("Save training checkpoints after each epoch?", default=True)

    resume_from_checkpoint = None
    if os.path.isdir(output_dir):
        ckpts = sorted(d for d in os.listdir(output_dir) if d.startswith("checkpoint-"))
        if ckpts and askYesNo(f"Found checkpoints in {output_dir} ({ckpts[-1]}). Resume from latest?", default=False):
            resume_from_checkpoint = True

    summary = trainStudent(
        model_name_or_path=base_model,
        dataset=dataset_path,
        output_dir=output_dir,
        method=method,
        epochs=epochs,
        learning_rate=lr,
        batch_size=batch_size,
        grad_accum=grad_accum,
        max_length=max_length,
        val_ratio=val_ratio,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        save_checkpoints=save_checkpoints,
        resume_from_checkpoint=resume_from_checkpoint,
        merge_adapter=merge_adapter,
    )

    SESSION["model_dir"] = summary["output_dir"]
    SESSION["merged_dir"] = summary["merged_dir"]

    print("\n[instill] Training summary:")
    print(f"  - Model saved to : {summary['output_dir']}")
    if summary["merged_dir"]:
        print(f"  - Merged model   : {summary['merged_dir']}")
    print(f"  - Train samples  : {summary['train_samples']} (loss={summary['train_loss']})")
    if summary["val_samples"]:
        print(f"  - Val samples    : {summary['val_samples']} (loss={summary['eval_loss']})")
    print(f"  - Elapsed time   : {summary['elapsed_seconds']}s")
    return summary


def promptPushToHub(default_dataset_files=None, default_model_dir=None):
    print("\n--- Push to HuggingFace Hub ---")

    target = askChoice("What would you like to push?", ["dataset", "model", "both"], default="model")

    detected = resolveHfToken() is not None
    if detected:
        print("[instill] Detected HuggingFace token in environment or local cache.")
    token = askSecret("HuggingFace token", env_detected=detected)

    private = askYesNo("Make repository private?", default=True)

    if target in ("dataset", "both"):
        files = default_dataset_files or SESSION.get("dataset_files")
        default_paths = ", ".join(files.values()) if isinstance(files, dict) else (files or "")
        raw_paths = askText("Dataset file(s) or folder to upload (comma-separated)", default=default_paths, required=True)
        path_list = [p.strip() for p in raw_paths.split(",") if p.strip()]
        repo_id = askText("Target HuggingFace dataset repo ID (e.g. username/my-distilled-data)", required=True)

        print(f"\n  Ready to upload dataset to '{repo_id}' (private={private}):")
        for p in path_list:
            print(f"    - {p}")
        if askYesNo("Confirm dataset upload?", default=False):
            pushDatasetToHub(path_list, repo_id=repo_id, private=private, token=token)
        else:
            print("[instill] Dataset upload cancelled.")

    if target in ("model", "both"):
        default_dir = default_model_dir or SESSION.get("merged_dir") or SESSION.get("model_dir") or ""
        model_dir = askText("Trained model folder to upload", default=default_dir, required=True)
        repo_id = askText("Target HuggingFace model repo ID (e.g. username/my-student-model)", required=True)

        print(f"\n  Ready to upload model folder '{model_dir}' to '{repo_id}' (private={private}).")
        if askYesNo("Confirm model upload?", default=False):
            pushModelToHub(model_dir, repo_id=repo_id, private=private, token=token)
        else:
            print("[instill] Model upload cancelled.")


def runFullPipeline():
    print("\n=== Full Instill Pipeline ===")
    saved = promptGenerateDataset()
    if not saved:
        return

    dataset_path = saved.get("jsonl") or saved.get("parquet")
    summary = promptTrainStudent(default_dataset_path=dataset_path)
    if not summary:
        return

    if askYesNo("\nPush dataset and/or trained student model to HuggingFace Hub?", default=False):
        promptPushToHub(
            default_dataset_files=saved,
            default_model_dir=summary.get("merged_dir") or summary.get("output_dir"),
        )


def showHardwareAndEnvironment():
    print("\n--- Hardware & Environment ---")
    hw = detectHardware()
    print(f"  Device         : {hw['device_name']} ({hw['device']})")
    if hw["vram_gb"]:
        print(f"  VRAM           : {hw['vram_gb']} GB")
    if hw["compute_capability"]:
        print(f"  CUDA capability: {hw['compute_capability'][0]}.{hw['compute_capability'][1]}")
    print(f"  Precision      : {'bf16' if hw['bf16'] else ('fp16' if hw['fp16'] else 'fp32')}")
    print(f"  bitsandbytes   : {'available' if hw['bitsandbytes'] else 'not available'}")
    print(f"  Recommendation : {hw['recommended']['note']}")

    print("\n  API keys / tokens detected:")
    for provider in config.TEACHER_PROVIDERS:
        if provider == "ollama":
            print(f"    - {provider:10s}: local (no key required, default {config.DEFAULT_ENDPOINTS['ollama']})")
        else:
            found = resolveApiKey(provider) is not None
            envs = "/".join(config.API_KEY_ENV_VARS[provider])
            print(f"    - {provider:10s}: {'found' if found else 'not set'} ({envs})")
    hf_found = resolveHfToken() is not None
    print(f"    - {'hf_hub':10s}: {'found' if hf_found else 'not set'} (HF_TOKEN or cached login)")


def menu():
    printBanner()
    while True:
        print("\nSelect an action:")
        print("  1. Run full pipeline (generate dataset -> train student -> optional HF push)")
        print("  2. Generate distillation dataset only")
        print("  3. Train student model (LoRA / QLoRA / Full)")
        print("  4. Push dataset or student model to HuggingFace Hub")
        print("  5. Hardware & environment check")
        print("  6. Exit")

        try:
            choice = input("\nChoice [1-6]: ").strip()
            if choice == "1":
                runFullPipeline()
            elif choice == "2":
                promptGenerateDataset()
            elif choice == "3":
                promptTrainStudent()
            elif choice == "4":
                promptPushToHub()
            elif choice == "5":
                showHardwareAndEnvironment()
            elif choice in ("6", "q", "quit", "exit"):
                print("Goodbye!")
                break
            else:
                print("Please enter a number from 1 to 6.")
        except KeyboardInterrupt:
            print("\n[instill] Action cancelled. Returning to menu.")
        except Exception as e:
            print(f"\n[instill] Error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        printBanner()
        showHardwareAndEnvironment()
    else:
        menu()
