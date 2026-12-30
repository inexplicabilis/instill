import json
import os
import random


def _buildMessages(question, answer, system_prompt=None):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": answer})
    return messages


def _normalizeRecords(dataset):
    """Accept either {question: answer} dict or list of {'question', 'answer'} dicts."""
    if isinstance(dataset, dict):
        return [
            {"question": q, "answer": a}
            for q, a in dataset.items()
            if isinstance(q, str) and q.strip() and isinstance(a, str) and a.strip()
        ]
    records = []
    for item in dataset:
        if isinstance(item, dict):
            q = item.get("question")
            a = item.get("answer")
            if (not q or not a) and isinstance(item.get("messages"), list):
                q, a = _extractFromMessages(item["messages"])
            if isinstance(q, str) and q.strip() and isinstance(a, str) and a.strip():
                records.append({"question": q.strip(), "answer": a.strip()})
    return records


def _extractFromMessages(messages):
    question = None
    answer = None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "user" and question is None and isinstance(content, str):
            question = content
        elif role == "assistant" and isinstance(content, str):
            answer = content
    return question, answer


def appendJsonl(path, question, answer, system_prompt=None):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    record = {
        "messages": _buildMessages(question, answer, system_prompt=system_prompt),
        "question": question,
        "answer": answer,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def saveJsonl(dataset, path, system_prompt=None):
    records = _normalizeRecords(dataset)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            payload = {
                "messages": _buildMessages(
                    rec["question"], rec["answer"], system_prompt=system_prompt
                ),
                "question": rec["question"],
                "answer": rec["answer"],
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(f"[storage] Saved {len(records)} rows to {path}")
    return path


def saveParquet(dataset, path, system_prompt=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    records = _normalizeRecords(dataset)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    questions = [r["question"] for r in records]
    answers = [r["answer"] for r in records]
    messages = [
        _buildMessages(r["question"], r["answer"], system_prompt=system_prompt)
        for r in records
    ]

    msg_struct = pa.struct([("role", pa.string()), ("content", pa.string())])
    schema = pa.schema([
        ("question", pa.string()),
        ("answer", pa.string()),
        ("messages", pa.list_(msg_struct)),
    ])
    table = pa.Table.from_pydict(
        {"question": questions, "answer": answers, "messages": messages},
        schema=schema,
    )
    pq.write_table(table, path)
    print(f"[storage] Saved {len(records)} rows to {path}")
    return path


def saveDataset(dataset, output_dir, name="dataset", formats=("jsonl", "parquet"), system_prompt=None):
    os.makedirs(output_dir, exist_ok=True)
    saved = {}
    for fmt in formats:
        fmt_lower = fmt.lower().lstrip(".")
        if fmt_lower == "jsonl":
            out_path = os.path.join(output_dir, f"{name}.jsonl")
            saved["jsonl"] = saveJsonl(dataset, out_path, system_prompt=system_prompt)
        elif fmt_lower == "parquet":
            out_path = os.path.join(output_dir, f"{name}.parquet")
            saved["parquet"] = saveParquet(dataset, out_path, system_prompt=system_prompt)
        else:
            raise ValueError(f"Unsupported dataset format: {fmt}")
    return saved


def loadDataset(path):
    """Load Q&A records from a .jsonl, .parquet, or .json file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    records = []

    if ext == ".jsonl":
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                records.extend(_normalizeRecords([item]))
    elif ext == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        rows = table.to_pylist()
        records = _normalizeRecords(rows)
    elif ext == ".json":
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        records = _normalizeRecords(data)
    else:
        raise ValueError(f"Unsupported dataset file extension: {ext}")

    print(f"[storage] Loaded {len(records)} rows from {path}")
    return records


def loadDatasetDict(path):
    """Load Q&A dataset as a {question: answer} mapping (preserving order)."""
    records = loadDataset(path)
    return {r["question"]: r["answer"] for r in records}


def splitDataset(records, val_ratio=0.1, test_ratio=0.0, seed=42):
    """Deterministically split records into train, val, and optional test lists."""
    items = _normalizeRecords(records)
    n = len(items)
    if n == 0:
        return [], [], []

    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    if n < 4:
        return shuffled, [], []

    test_count = int(round(n * test_ratio)) if test_ratio > 0 else 0
    val_count = int(round(n * val_ratio)) if val_ratio > 0 else 0

    if val_ratio > 0 and val_count == 0:
        val_count = 1
    if test_ratio > 0 and test_count == 0 and n >= 5:
        test_count = 1

    # Always keep at least 1 training example
    while val_count + test_count >= n and (val_count > 0 or test_count > 0):
        if test_count > 0:
            test_count -= 1
        elif val_count > 0:
            val_count -= 1

    test_set = shuffled[:test_count]
    val_set = shuffled[test_count:test_count + val_count]
    train_set = shuffled[test_count + val_count:]
    return train_set, val_set, test_set
