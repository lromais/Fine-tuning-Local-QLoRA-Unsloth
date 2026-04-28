"""
01_generate_dataset.py
======================
Gera um dataset de fine-tuning para especialista em Python usando
um modelo grande local (via Ollama) como "professor".

Pré-requisitos:
  pip install ollama datasets tqdm
  ollama pull qwen2.5:72b   # ~40GB RAM, roda na CPU
  # alternativa mais leve:
  ollama pull qwen2.5:32b   # ~18GB RAM

Uso:
  python 01_generate_dataset.py
  python 01_generate_dataset.py --model qwen2.5:32b --samples 5000
"""

import argparse
import json
import random
import time
from pathlib import Path

import ollama
from datasets import Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
DEFAULT_MODEL  = "qwen2.5:72b"
DEFAULT_SAMPLES = 10_000
OUTPUT_DIR     = Path("./dataset")

# ---------------------------------------------------------------------------
# Templates de prompts para cobrir diferentes habilidades Python
# ---------------------------------------------------------------------------
PROMPT_TEMPLATES = [
    # --- Geração de código ---
    "Escreva uma função Python que {task}. Inclua docstring, type hints e trate possíveis exceções.",
    "Implemente em Python uma classe que representa {concept}. Use dataclasses ou Pydantic quando adequado.",
    "Crie um script Python completo que {task}. O código deve ser production-ready com logging e tratamento de erros.",
    "Escreva um decorator Python que {task}. Explique como funciona e dê um exemplo de uso.",

    # --- Debugging / revisão ---
    "O código Python abaixo tem um bug. Identifique, explique o problema e corrija:\n```python\n{buggy_code}\n```",
    "Revise o código Python a seguir e sugira melhorias de legibilidade, performance e pythonismo:\n```python\n{code_to_review}\n```",

    # --- Explicação de conceitos ---
    "Explique o conceito de {concept} em Python com exemplos práticos do mundo real.",
    "Qual a diferença entre {concept_a} e {concept_b} em Python? Quando usar cada um?",
    "Como funciona {mechanism} internamente em Python? Explique com código e analogias.",

    # --- Boas práticas ---
    "Quais são as melhores práticas para {topic} em Python? Mostre exemplos de código ruim vs bom.",
    "Como estruturar um projeto Python que {scenario}? Mostre a estrutura de pastas e os principais módulos.",

    # --- Testes ---
    "Escreva testes unitários com pytest para a seguinte função Python:\n```python\n{function_code}\n```",
    "Como testar {scenario} em Python usando pytest e mocks? Mostre exemplos completos.",

    # --- Bibliotecas populares ---
    "Mostre como usar {library} em Python para {task}. Inclua exemplo completo e explicação.",
    "Como fazer {task} com pandas/numpy de forma eficiente? Evite loops desnecessários.",
]

# Valores para substituição nos templates
TASKS = [
    "calcular a média móvel de uma série temporal",
    "validar CPF e CNPJ brasileiros",
    "fazer scraping respeitando rate limiting",
    "implementar um cache LRU com TTL",
    "parsear e transformar arquivos JSON aninhados",
    "conectar e consultar um banco PostgreSQL com connection pooling",
    "criar uma API REST simples com FastAPI",
    "processar arquivos CSV grandes sem carregar tudo na memória",
    "implementar retry com backoff exponencial",
    "serializar e deserializar objetos complexos",
    "criar um pipeline de dados com generators",
    "implementar um observer pattern",
    "fazer autenticação JWT em FastAPI",
    "criar um context manager para gerenciar recursos",
    "paralelizar tarefas I/O com asyncio",
    "implementar paginação eficiente em uma API",
    "criar um sistema de plugins simples",
    "monitorar performance de funções com profiling",
    "gerar relatórios PDF a partir de dados tabulares",
    "implementar filas com multiprocessing",
]

CONCEPTS = [
    "generators e lazy evaluation",
    "metaclasses",
    "descriptors",
    "context managers",
    "closures e escopo",
    "decorators com parâmetros",
    "GIL e threading vs multiprocessing",
    "slots em classes",
    "property vs atributos públicos",
    "abstract base classes",
    "Protocol e duck typing",
    "dataclasses vs NamedTuple vs TypedDict",
    "gerenciamento de memória e garbage collection",
    "comprensões de lista, dict e set",
    "walrus operator e expressões de atribuição",
]

BUGGY_CODES = [
    """def flatten(lst):
    result = []
    for item in lst:
        if type(item) == list:
            result.extend(flatten(item))
        result.append(item)
    return result""",

    """def memoize(func):
    cache = {}
    def wrapper(*args):
        if args not in cache:
            cache[args] = func(*args)
        return cache
    return wrapper""",

    """class Singleton:
    instance = None
    def __new__(cls):
        if cls.instance is None:
            cls.instance = super().__new__(cls)
        return cls.instance
    
    def __init__(self):
        self.data = []  # bug: reinicializado a cada instância""",

    """import threading

def increment(counter, n):
    for _ in range(n):
        counter['value'] += 1

counter = {'value': 0}
threads = [threading.Thread(target=increment, args=(counter, 1000)) for _ in range(10)]
for t in threads: t.start()
for t in threads: t.join()
print(counter['value'])  # raramente imprime 10000""",
]

LIBRARIES = [
    "requests", "httpx", "aiohttp", "pandas", "polars", "sqlalchemy",
    "pydantic", "fastapi", "celery", "redis-py", "boto3", "pytest",
]


def build_prompt() -> str:
    """Seleciona e preenche um template aleatório."""
    template = random.choice(PROMPT_TEMPLATES)

    replacements = {
        "{task}":            random.choice(TASKS),
        "{concept}":         random.choice(CONCEPTS),
        "{concept_a}":       random.choice(CONCEPTS),
        "{concept_b}":       random.choice(CONCEPTS),
        "{mechanism}":       random.choice(CONCEPTS),
        "{topic}":           random.choice(CONCEPTS),
        "{scenario}":        random.choice(TASKS),
        "{buggy_code}":      random.choice(BUGGY_CODES),
        "{code_to_review}":  random.choice(BUGGY_CODES),
        "{function_code}":   random.choice(BUGGY_CODES),
        "{library}":         random.choice(LIBRARIES),
    }

    for key, value in replacements.items():
        template = template.replace(key, value)

    return template


def query_teacher(model: str, prompt: str, max_retries: int = 3) -> str | None:
    """Consulta o modelo professor via Ollama."""
    for attempt in range(max_retries):
        try:
            response = ollama.chat(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Você é um especialista sênior em Python com mais de 15 anos de experiência. "
                            "Suas respostas são precisas, práticas, bem explicadas e seguem as melhores "
                            "práticas da linguagem. Sempre inclua exemplos de código funcionais quando relevante."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                options={"temperature": 0.7, "num_predict": 1024},
            )
            return response["message"]["content"].strip()
        except Exception as e:
            print(f"\n  [Tentativa {attempt+1}/{max_retries}] Erro: {e}")
            time.sleep(2 ** attempt)
    return None


def filter_quality(response: str, min_chars: int = 200) -> bool:
    """Filtragem básica de qualidade da resposta."""
    if len(response) < min_chars:
        return False
    if "desculpe" in response.lower() and len(response) < 300:
        return False
    return True


def main(model: str, n_samples: int):
    OUTPUT_DIR.mkdir(exist_ok=True)
    raw_file = OUTPUT_DIR / "raw_pairs.jsonl"

    print(f"\n{'='*60}")
    print(f"  Modelo professor : {model}")
    print(f"  Amostras alvo    : {n_samples}")
    print(f"  Saída            : {raw_file}")
    print(f"{'='*60}\n")

    pairs = []
    skipped = 0

    # Carrega progresso anterior se existir
    if raw_file.exists():
        with open(raw_file) as f:
            pairs = [json.loads(line) for line in f]
        print(f"  Retomando: {len(pairs)} pares já gerados.\n")

    with open(raw_file, "a") as f_out, tqdm(
        total=n_samples, initial=len(pairs), desc="Gerando pares"
    ) as pbar:
        while len(pairs) < n_samples:
            prompt = build_prompt()
            response = query_teacher(model, prompt)

            if response and filter_quality(response):
                pair = {
                    "conversations": [
                        {"role": "user",      "content": prompt},
                        {"role": "assistant", "content": response},
                    ]
                }
                pairs.append(pair)
                f_out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                pbar.update(1)
            else:
                skipped += 1

    print(f"\n  Geração completa!")
    print(f"  Pares válidos : {len(pairs)}")
    print(f"  Ignorados     : {skipped}")

    # Salva como dataset HuggingFace
    hf_dataset = Dataset.from_list(pairs)
    hf_dataset.save_to_disk(str(OUTPUT_DIR / "hf_dataset"))
    print(f"  Dataset HF salvo em: {OUTPUT_DIR / 'hf_dataset'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default=DEFAULT_MODEL,   help="Modelo Ollama a usar como professor")
    parser.add_argument("--samples", default=DEFAULT_SAMPLES, type=int, help="Número de pares a gerar")
    args = parser.parse_args()
    main(args.model, args.samples)
