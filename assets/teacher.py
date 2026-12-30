import os
import time
import assets.config
from assets.storage import appendJsonl, loadDatasetDict

SYSTEM = assets.config.SYSTEM_PROMPT


def resolveApiKey(provider, key=None):
    if key:
        return key
    for env_var in assets.config.API_KEY_ENV_VARS.get(provider, ()):
        value = os.environ.get(env_var)
        if value:
            return value
    return None


class Builders:
    """Each method returns a function: question -> answer."""

    @staticmethod
    def openai(model, endpoint, key, system_prompt=None):
        base_url = endpoint or None
        prompt = system_prompt if system_prompt is not None else SYSTEM
        print(f"[openai] Creating client (model={model}, endpoint={base_url})")
        from openai import OpenAI
        client = OpenAI(api_key=resolveApiKey("openai", key), base_url=base_url)

        def ask(q):
            print("[openai] Sending request")
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": q},
                ],
            )
            print(f"[openai] Response received (finish_reason={r.choices[0].finish_reason})")
            return r.choices[0].message.content
        return ask

    @staticmethod
    def anthropic(model, endpoint, key, system_prompt=None):
        base_url = endpoint or None
        prompt = system_prompt if system_prompt is not None else SYSTEM
        print(f"[anthropic] Creating client (model={model}, endpoint={base_url})")
        from anthropic import Anthropic
        client = Anthropic(api_key=resolveApiKey("anthropic", key), base_url=base_url)

        def ask(q):
            print("[anthropic] Sending request")
            r = client.messages.create(
                model=model,
                max_tokens=4096,
                system=prompt,
                messages=[{"role": "user", "content": q}],
            )
            print(f"[anthropic] Response received (stop_reason={r.stop_reason})")
            if r.stop_reason == "max_tokens":
                raise ValueError("answer was cut off")
            return "".join(b.text for b in r.content if b.type == "text")
        return ask

    @staticmethod
    def gemini(model, endpoint, key, system_prompt=None):
        base_url = endpoint or None
        prompt = system_prompt if system_prompt is not None else SYSTEM
        print(f"[gemini] Creating client (model={model}, endpoint={base_url})")
        from google import genai
        from google.genai import types
        options = types.HttpOptions(base_url=base_url) if base_url else None
        client = genai.Client(api_key=resolveApiKey("gemini", key), http_options=options)

        def ask(q):
            print("[gemini] Sending request")
            r = client.models.generate_content(
                model=model,
                contents=q,
                config=types.GenerateContentConfig(system_instruction=prompt),
            )
            print("[gemini] Response received")
            return r.text
        return ask

    @staticmethod
    def ollama(model, endpoint, key, system_prompt=None):
        host = endpoint or assets.config.DEFAULT_ENDPOINTS["ollama"]
        prompt = system_prompt if system_prompt is not None else SYSTEM
        print(f"[ollama] Creating client (model={model}, endpoint={host})")
        from ollama import Client
        client = Client(host=host)  # no key needed locally

        def ask(q):
            print("[ollama] Sending request")
            r = client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": q},
                ],
            )
            print("[ollama] Response received")
            return r.message.content
        return ask


def buildStudentDataset(
    provider,
    model,
    endpoint,
    questions,
    key=None,
    system_prompt=None,
    checkpoint_path=None,
    resume=True,
    max_retries=2,
):
    print(f"[dataset] Starting (provider={provider}, model={model})")

    match provider:
        case "openai":
            ask = Builders.openai(model, endpoint, key, system_prompt=system_prompt)
        case "anthropic":
            ask = Builders.anthropic(model, endpoint, key, system_prompt=system_prompt)
        case "gemini":
            ask = Builders.gemini(model, endpoint, key, system_prompt=system_prompt)
        case "ollama":
            ask = Builders.ollama(model, endpoint, key, system_prompt=system_prompt)
        case _:
            print(f"[dataset] Unknown provider: {provider}")
            raise ValueError(f"Unknown provider: {provider}")

    dataset = {}
    resumed = 0
    if checkpoint_path and resume and os.path.isfile(checkpoint_path):
        dataset = loadDatasetDict(checkpoint_path)
        resumed = len(dataset)
        if resumed:
            print(f"[dataset] Resumed {resumed} existing answers from {checkpoint_path}")

    duplicates = empty = failed = newly_saved = 0
    total = len(questions)

    try:
        for i, question in enumerate(questions, start=1):
            if question in dataset:
                duplicates += 1
                print(f"[dataset] #{i}/{total} Skipped duplicate/existing: {question!r}")
                continue

            print(f"[dataset] #{i}/{total} Asking: {question!r}")
            answer = None
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    answer = ask(question)
                    last_error = None
                    break
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    last_error = e
                    if attempt < max_retries:
                        wait = 2 ** attempt
                        print(
                            f"[dataset] #{i}/{total} Attempt {attempt + 1} failed "
                            f"({type(e).__name__}: {e}); retrying in {wait}s..."
                        )
                        time.sleep(wait)

            if last_error is not None:
                failed += 1
                print(f"[dataset] #{i}/{total} Failed on {question!r}: {type(last_error).__name__}: {last_error}")
                continue

            if answer and answer.strip():  # skip empty replies
                clean_answer = answer.strip()
                dataset[question] = clean_answer
                newly_saved += 1
                if checkpoint_path:
                    appendJsonl(checkpoint_path, question, clean_answer)
                print(f"[dataset] #{i}/{total} Saved answer ({len(clean_answer)} chars)")
            else:
                empty += 1
                print(f"[dataset] #{i}/{total} Skipped empty reply")
    except KeyboardInterrupt:
        print("\n[dataset] Interrupted by user — keeping all answers saved so far.")

    print(
        f"[dataset] Done: {len(dataset)} total ({resumed} resumed, {newly_saved} new), "
        f"{duplicates} skipped/duplicates, {empty} empty, {failed} failed"
    )
    return dataset
