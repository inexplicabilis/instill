import json
import os
import assets.config

QUESTION_COLUMNS = assets.config.QUESTION_PARAQUET

IGNORED_FILENAMES = {".gitattributes", ".ds_store", "thumbs.db", "license", "readme", "readme.md"}
IGNORED_EXTENSIONS = {".md", ".lock", ".pyc", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip"}


def readParquet(file_path, column=None):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(file_path)
    names = parquet.schema_arrow.names

    if column is None:
        lowered = {n.lower(): n for n in names}
        column = next((lowered[c] for c in QUESTION_COLUMNS if c in lowered), None)

    if column not in names:
        print(f"[questions] No question column in {file_path}, columns are: {names}")
        return []

    print(f"[questions] Using column {column!r} from {file_path}")
    questions = []
    for batch in parquet.iter_batches(columns=[column]):
        for value in batch.column(0).to_pylist():
            if isinstance(value, str) and value.strip():
                questions.append(value.strip())
    return questions


def _extractFromDict(record, column=None):
    if not isinstance(record, dict):
        return None

    if column is not None:
        value = record.get(column)
        return value.strip() if isinstance(value, str) and value.strip() else None

    lowered = {k.lower(): k for k in record.keys()}
    key = next((lowered[c] for c in QUESTION_COLUMNS if c in lowered), None)
    if key is not None:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
    return None


def readJsonl(file_path, column=None):
    questions = []
    with open(file_path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if isinstance(record, str) and record.strip():
                questions.append(record.strip())
            else:
                q = _extractFromDict(record, column)
                if q:
                    questions.append(q)
    return questions


def readJson(file_path, column=None):
    with open(file_path, encoding="utf-8-sig") as f:
        data = json.load(f)

    questions = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, str) and item.strip():
                questions.append(item.strip())
            else:
                q = _extractFromDict(item, column)
                if q:
                    questions.append(q)
    elif isinstance(data, dict):
        q = _extractFromDict(data, column)
        if q:
            questions.append(q)
        else:
            for k in data.keys():
                if isinstance(k, str) and k.strip():
                    questions.append(k.strip())
    return questions


def _readQuestionFile(file_path, column=None):
    name = os.path.basename(file_path).lower()
    ext = os.path.splitext(name)[1]

    if name in IGNORED_FILENAMES or ext in IGNORED_EXTENSIONS:
        return []

    if ext == ".parquet":
        return readParquet(file_path, column)
    if ext == ".jsonl":
        return readJsonl(file_path, column)
    if ext == ".json":
        return readJson(file_path, column)

    with open(file_path, encoding="utf-8-sig") as f:
        return [line.strip() for line in f if line.strip()]


def getQuestions(provider, path, column=None, limit=None):
    paths = [path] if isinstance(path, (str, os.PathLike)) else list(path)

    if provider == "local":
        sources = paths
    elif provider in ("huggingface", "hf"):
        from huggingface_hub import snapshot_download

        sources = []
        for repo_id in paths:
            print(f"[questions] Downloading dataset {repo_id}")
            sources.append(snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                ignore_patterns=["*.md", ".gitattributes"],  # not questions
            ))
    else:
        print(f"[questions] Unknown provider: {provider}")
        raise ValueError(f"Unknown provider: {provider}")

    questions = []
    for source in sources:
        source_str = os.fspath(source)
        if os.path.isfile(source_str):
            print(f"[questions] Reading file {source_str}")
            try:
                found = _readQuestionFile(source_str, column)
            except (OSError, ValueError, json.JSONDecodeError) as e:
                print(f"[questions] Skipped {source_str}: {type(e).__name__}: {e}")
                continue
            questions.extend(found)
            print(f"[questions] {source_str}: {len(found)} questions")
            continue

        if not os.path.isdir(source_str):
            print(f"[questions] Path not found: {source_str}")
            raise ValueError(f"Path not found: {source_str}")

        print(f"[questions] Reading files from {source_str}")
        for root, dirs, files in os.walk(source_str):
            dirs.sort()  # same order on every run
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in sorted(files):
                if name.startswith("."):
                    continue
                file_path = os.path.join(root, name)
                try:
                    found = _readQuestionFile(file_path, column)
                except (OSError, ValueError, json.JSONDecodeError) as e:
                    print(f"[questions] Skipped {file_path}: {type(e).__name__}: {e}")
                    continue
                if found:
                    questions.extend(found)
                    print(f"[questions] {file_path}: {len(found)} questions")

    if limit is not None and limit > 0:
        questions = questions[:limit]

    print(f"[questions] Done: {len(questions)} questions")
    return questions
