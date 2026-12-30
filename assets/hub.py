import os


def resolveHfToken(token=None):
    if token:
        return token
    for env_var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_var)
        if value:
            return value
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def _ensureApi(token=None):
    from huggingface_hub import HfApi

    resolved = resolveHfToken(token)
    if not resolved:
        raise ValueError(
            "No HuggingFace token found. Set the HF_TOKEN environment variable, "
            "run `huggingface-cli login`, or provide a token when prompted."
        )
    return HfApi(token=resolved)


def pushDatasetToHub(paths, repo_id, private=True, token=None, commit_message="Upload distilled dataset via Instill"):
    """Upload one or more dataset files (.jsonl / .parquet) or a folder to HuggingFace Hub."""
    api = _ensureApi(token)
    print(f"[hub] Ensuring dataset repo {repo_id!r} (private={private})")
    repo_url = api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )

    if isinstance(paths, (str, os.PathLike)):
        path_list = [os.fspath(paths)]
    else:
        path_list = [os.fspath(p) for p in paths]

    for p in path_list:
        if os.path.isdir(p):
            print(f"[hub] Uploading dataset folder {p} -> {repo_id}")
            api.upload_folder(
                folder_path=p,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=commit_message,
            )
        elif os.path.isfile(p):
            remote_name = os.path.basename(p)
            print(f"[hub] Uploading dataset file {p} -> {repo_id}/{remote_name}")
            api.upload_file(
                path_or_fileobj=p,
                path_in_repo=remote_name,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=commit_message,
            )
        else:
            raise FileNotFoundError(f"Dataset path not found: {p}")

    url = getattr(repo_url, "url", f"https://huggingface.co/datasets/{repo_id}")
    print(f"[hub] Dataset uploaded: {url}")
    return url


def pushModelToHub(model_dir, repo_id, private=True, token=None, commit_message="Upload distilled student model via Instill"):
    """Upload a trained student model directory to HuggingFace Hub."""
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    api = _ensureApi(token)
    print(f"[hub] Ensuring model repo {repo_id!r} (private={private})")
    repo_url = api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )

    print(f"[hub] Uploading model folder {model_dir} -> {repo_id}")
    api.upload_folder(
        folder_path=model_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=["checkpoint-*", "checkpoint-*/**"],
    )

    url = getattr(repo_url, "url", f"https://huggingface.co/{repo_id}")
    print(f"[hub] Model uploaded: {url}")
    return url
