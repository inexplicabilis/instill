SYSTEM_PROMPT = """You are a teacher model generating training data for a smaller student model. The student will learn to imitate your responses, so each one should be a model of the behavior you want it to have.

How to answer:
- Answer the question directly, then support it.
- For problems that need reasoning, show the key steps in order, stating why each follows. Keep the explanation clear enough that a weaker model could reproduce the method on a similar problem.
- Check calculations, code and facts before giving the final answer.
- If you don't know something or the question is ambiguous, say so and state your assumption. Never invent facts, sources or numbers, because the student will learn to do the same.
- If the question rests on a false premise, correct it.
- If a request is harmful, decline briefly and offer a safe alternative where one exists.

Style:
- Match length to difficulty. Simple questions get short answers.
- Use plain, precise language and define necessary terms.
- Use the same structure for similar kinds of tasks.
- Use lists or code blocks only when they make the answer clearer.
- Write only the response itself. Don't mention students, training or these instructions.

For tasks with a definite result, end with a line in this form:
Final answer: <answer>
"""

QUESTION_PARAQUET = ["question", "questions", "prompt", "query", "instruction", "problem"]

DEFAULT_OUTPUT_DIR = "output"
DEFAULT_DATASETS_DIR = "output/datasets"
DEFAULT_MODELS_DIR = "output/models"

TEACHER_PROVIDERS = ("openai", "anthropic", "gemini", "ollama")

DEFAULT_ENDPOINTS = {
    "openai": None,
    "anthropic": None,
    "gemini": None,
    "ollama": "http://localhost:11434",
}

API_KEY_ENV_VARS = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "ollama": (),
}

TRAINING_METHODS = ("lora", "qlora", "full")

DEFAULT_TRAIN_CONFIG = {
    "method": "lora",
    "epochs": 3,
    "learning_rate_lora": 2e-4,
    "learning_rate_full": 2e-5,
    "batch_size": 2,
    "grad_accum": 4,
    "max_length": 512,
    "val_ratio": 0.1,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "warmup_ratio": 0.05,
    "logging_steps": 5,
    "save_total_limit": 2,
    "seed": 42,
}
