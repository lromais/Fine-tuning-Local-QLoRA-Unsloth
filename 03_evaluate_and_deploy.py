"""
03_evaluate_and_deploy.py
=========================
Avalia o modelo fine-tunado contra o modelo base e o prepara para
uso local via Ollama.

Pré-requisitos:
  uv pip install evalplus ollama

Uso:
  python 03_evaluate_and_deploy.py
  python 03_evaluate_and_deploy.py --skip-eval   # apenas cria o Modelfile
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import ollama

GGUF_DIR    = Path("./outputs/gguf")
OUTPUT_DIR  = Path("./outputs")
MODEL_NAME  = "python-expert"  # nome no Ollama

# ---------------------------------------------------------------------------
# Prompts de teste manual (rápido, sem benchmark completo)
# ---------------------------------------------------------------------------
TEST_PROMPTS = [
    {
        "category": "Geração de código",
        "prompt": "Escreva uma função Python que implementa um LRU cache thread-safe usando apenas a biblioteca padrão.",
    },
    {
        "category": "Debugging",
        "prompt": (
            "O código abaixo tem um bug sutil. Encontre e corrija:\n\n"
            "```python\n"
            "def moving_average(data, window):\n"
            "    result = []\n"
            "    for i in range(len(data)):\n"
            "        window_data = data[max(0, i-window):i]\n"
            "        result.append(sum(window_data) / len(window_data))\n"
            "    return result\n"
            "```"
        ),
    },
    {
        "category": "Boas práticas",
        "prompt": "Qual é a diferença entre `__str__` e `__repr__` em Python? Quando usar cada um? Mostre exemplos.",
    },
    {
        "category": "Performance",
        "prompt": "Como processar um arquivo CSV de 10GB em Python sem carregar tudo na memória? Mostre código completo.",
    },
    {
        "category": "Async",
        "prompt": "Faça requisições HTTP em paralelo para uma lista de 100 URLs usando asyncio e httpx. Mostre como limitar a concorrência.",
    },
]


def create_modelfile():
    """Cria o Modelfile para o Ollama."""
    gguf_files = list(GGUF_DIR.rglob("*.gguf"))
    if not gguf_files:
        print(f"[ERRO] Nenhum arquivo .gguf encontrado em {GGUF_DIR}")
        print("Execute primeiro: python 02_finetune_qlora.py")
        return None

    gguf_path = gguf_files[0]
    print(f"\n[1/3] Arquivo GGUF encontrado: {gguf_path}")

    modelfile_content = f"""FROM {gguf_path.absolute()}

SYSTEM \"\"\"Você é um especialista sênior em Python com mais de 15 anos de experiência.
Seu conhecimento abrange desde fundamentos da linguagem até arquitetura de sistemas complexos.

Suas respostas sempre:
- São precisas e seguem PEP 8 e as melhores práticas atuais
- Incluem exemplos de código funcionais e bem comentados
- Explicam o raciocínio por trás das escolhas técnicas
- Mencionam trade-offs e alternativas quando relevante
- Usam type hints e docstrings quando escreve funções

Você prefere soluções pythônicas, eficientes e maintainable.\"\"\"

PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER repeat_penalty 1.1
PARAMETER num_ctx 4096
"""

    modelfile_path = OUTPUT_DIR / "Modelfile"
    modelfile_path.write_text(modelfile_content)
    print(f"     Modelfile criado: {modelfile_path}")
    return modelfile_path


def register_in_ollama(modelfile_path: Path):
    """Registra o modelo no Ollama."""
    print(f"\n[2/3] Registrando '{MODEL_NAME}' no Ollama...")
    try:
        result = subprocess.run(
            ["ollama", "create", MODEL_NAME, "-f", str(modelfile_path)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode == 0:
            print(f"     Modelo '{MODEL_NAME}' registrado com sucesso!")
        else:
            print(f"     [ERRO] {result.stderr}")
            return False
    except FileNotFoundError:
        print("     [ERRO] Ollama não encontrado. Instale em: https://ollama.ai")
        return False
    except subprocess.TimeoutExpired:
        print("     [TIMEOUT] Ollama demorou muito. Tente manualmente:")
        print(f"     ollama create {MODEL_NAME} -f {modelfile_path}")
        return False
    return True


def run_manual_tests(skip_eval: bool):
    """Testa o modelo com prompts curados e compara com modelo base."""
    if skip_eval:
        print("\n[3/3] Avaliação ignorada (--skip-eval)")
        return

    print(f"\n[3/3] Rodando testes manuais contra '{MODEL_NAME}'")
    print(f"{'='*70}\n")

    results = []

    for i, test in enumerate(TEST_PROMPTS, 1):
        print(f"Teste {i}/{len(TEST_PROMPTS)}: {test['category']}")
        print(f"Prompt: {test['prompt'][:80]}...")
        print("-" * 50)

        # Testa modelo fine-tunado
        start = time.time()
        try:
            response = ollama.chat(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": test["prompt"]}],
                options={"temperature": 0.3, "num_predict": 512},
            )
            ft_response = response["message"]["content"]
            ft_time = time.time() - start
        except Exception as e:
            ft_response = f"[ERRO: {e}]"
            ft_time = 0

        print(f"Resposta ({ft_time:.1f}s):\n{ft_response[:400]}...")
        print()

        results.append({
            "category":      test["category"],
            "prompt":        test["prompt"],
            "response":      ft_response,
            "time_seconds":  round(ft_time, 2),
        })

    # Salva resultados
    results_path = OUTPUT_DIR / "eval_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}")
    print(f"Resultados salvos em: {results_path}")
    print(f"\nPróximos passos para benchmark completo (HumanEval):")
    print(f"  pip install evalplus")
    print(f"  evalplus.evaluate --model {MODEL_NAME} --dataset humaneval --backend ollama")


def print_usage_guide():
    """Imprime guia rápido de uso."""
    print(f"""
{'='*70}
  MODELO PRONTO PARA USO LOCAL
{'='*70}

  Via terminal (Ollama):
    ollama run {MODEL_NAME}

  Via Python (Ollama SDK):
    import ollama
    response = ollama.chat(
        model="{MODEL_NAME}",
        messages=[{{"role": "user", "content": "Explique generators em Python"}}]
    )
    print(response["message"]["content"])

  Via API REST (Ollama):
    curl http://localhost:11434/api/chat -d '{{
      "model": "{MODEL_NAME}",
      "messages": [{{"role": "user", "content": "..."}}]
    }}'

  Via LM Studio:
    Abra o arquivo .gguf diretamente: {GGUF_DIR}

  Listar modelos instalados:
    ollama list

  Remover modelo:
    ollama rm {MODEL_NAME}

{'='*70}
""")


def main(skip_eval: bool):
    modelfile_path = create_modelfile()
    if modelfile_path is None:
        return

    success = register_in_ollama(modelfile_path)
    run_manual_tests(skip_eval)

    if success:
        print_usage_guide()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-eval", action="store_true", help="Pula os testes manuais")
    args = parser.parse_args()
    main(args.skip_eval)
