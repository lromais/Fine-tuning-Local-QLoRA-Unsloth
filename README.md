# 🐍 Python Expert — Fine-tuning Local com QLoRA + Unsloth

Pipeline completo para treinar um modelo especialista em Python rodando 100% no seu notebook, sem depender de APIs externas.

**Hardware testado:** RTX 4060 8GB VRAM · 32GB RAM · i7 13ª geração

---

## 📁 Estrutura do projeto

```
python-expert-finetune/
├── 01_generate_dataset.py    # Gera dataset usando modelo professor (Ollama)
├── 02_finetune_qlora.py      # Fine-tuning QLoRA com Unsloth
├── 03_evaluate_and_deploy.py # Avalia e registra no Ollama
├── README.md
├── dataset/                  # Criado automaticamente
│   ├── raw_pairs.jsonl
│   └── hf_dataset/
└── outputs/                  # Criado automaticamente
    ├── lora_adapters/
    ├── merged_model/
    ├── gguf/
    ├── Modelfile
    └── eval_results.json
```

---

## ⚙️ Instalação

### 1. Instalar Ollama (modelo professor)

```bash
# Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Windows: baixar o instalador em https://ollama.ai
```

### 2. Baixar o modelo professor

```bash
# Recomendado (precisa de ~20GB RAM livre além do sistema):
ollama pull qwen2.5:32b

# Se tiver 40GB+ RAM disponível (melhor qualidade):
ollama pull qwen2.5:72b

# Alternativa mais leve (~8GB RAM):
ollama pull qwen2.5:14b
```

### 3. Criar ambiente virtual e instalar dependências

```bash
# Instalar UV (gerenciador de pacotes rápido)
pip install uv

# Criar ambiente com Python 3.11
uv venv unsloth_env --python 3.11

# Ativar (Linux/macOS)
source unsloth_env/bin/activate

# Ativar (Windows)
.\unsloth_env\Scripts\activate

# Instalar Unsloth com suporte CUDA automático
uv pip install unsloth --torch-backend=auto

# Instalar dependências restantes
uv pip install trl datasets transformers ollama tqdm evalplus
```

---

## 🚀 Execução passo a passo

### Etapa 1 — Gerar o dataset de treinamento

```bash
# Gera 10.000 pares instrução→resposta (padrão)
python 01_generate_dataset.py

# Personalizar: modelo e quantidade de amostras
python 01_generate_dataset.py --model qwen2.5:32b --samples 5000
```

**Tempo estimado:** 6–24h dependendo do modelo professor e quantidade de amostras.
O script tem **retomada automática** — se interrompido, continua de onde parou.

> 💡 **Dica:** Rode de noite. Com `qwen2.5:32b` você gera ~500 amostras/hora.

---

### Etapa 2 — Fine-tuning com QLoRA

```bash
# Treino padrão: Qwen2.5-Coder-7B por 3 épocas
python 02_finetune_qlora.py

# Teste rápido (500 steps ~30min): para validar que está funcionando
python 02_finetune_qlora.py --max-steps 500

# Outros modelos disponíveis
python 02_finetune_qlora.py --model phi3.5-mini     # menor, mais rápido
python 02_finetune_qlora.py --model llama3.1-8b     # alternativa sólida
python 02_finetune_qlora.py --model mistral-7b      # clássico

# Controle de épocas
python 02_finetune_qlora.py --epochs 5
```

**Tempo estimado com RTX 4060 8GB:**
| Dataset | Steps | Tempo |
|---------|-------|-------|
| 5.000 amostras | ~1.900 | ~2h |
| 10.000 amostras | ~3.750 | ~4h |
| 20.000 amostras | ~7.500 | ~8h |

**Monitorar VRAM em outra aba do terminal:**
```bash
watch -n 2 nvidia-smi
```

**O que esperar na saída:**
```
[1/5] Carregando modelo: unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit
[2/5] Configurando adaptadores LoRA (r=16)
     Parâmetros treináveis: 41,943,040 (1.63% do total)
[3/5] Preparando dataset: ./dataset/hf_dataset
     Treino: 9,500 | Validação: 500
[4/5] Iniciando treino
     Steps totais: 3,750
     ...
{'loss': 0.8234, 'learning_rate': 1.8e-4, 'epoch': 0.5}
{'loss': 0.6102, 'learning_rate': 1.2e-4, 'epoch': 1.0}
{'eval_loss': 0.5891, ...}
```

> ⚠️ **Se ocorrer OOM (Out of Memory):** Edite `02_finetune_qlora.py` e reduza `MAX_SEQ_LENGTH` de 2048 para 1024, ou `GRADIENT_ACCUM_STEPS` de 8 para 4.

---

### Etapa 3 — Avaliar e publicar no Ollama

```bash
# Avalia e registra o modelo no Ollama
python 03_evaluate_and_deploy.py

# Apenas registra, sem rodar testes
python 03_evaluate_and_deploy.py --skip-eval
```

Após concluir, use o modelo diretamente:

```bash
ollama run python-expert
```

---

## 🧪 Benchmark completo (opcional)

```bash
# HumanEval — benchmark padrão de código Python
evalplus.evaluate \
  --model python-expert \
  --dataset humaneval \
  --backend ollama

# MBPP — outra suite de problemas Python
evalplus.evaluate \
  --model python-expert \
  --dataset mbpp \
  --backend ollama
```

Scores de referência para comparação:
| Modelo | HumanEval Pass@1 |
|--------|-----------------|
| Qwen2.5-Coder-7B base | ~88% |
| Após fine-tuning (esperado) | ~88–93% |
| GPT-4o | ~90% |

---

## 🔧 Troubleshooting

**CUDA out of memory:**
```python
# Em 02_finetune_qlora.py, reduza:
MAX_SEQ_LENGTH = 1024  # era 2048
BATCH_SIZE = 1         # já é 1, não mexer
GRADIENT_ACCUM_STEPS = 4  # era 8
```

**Ollama não encontra o modelo:**
```bash
ollama list  # verifica modelos instalados
ollama pull qwen2.5:32b  # re-baixa se necessário
```

**Dataset muito pequeno (< 1000 amostras):**
O modelo pode fazer overfitting. Reduza `--epochs 1` ou aumente o dataset.

**Loss não converge (fica acima de 1.5):**
- Learning rate pode estar alta: reduza `LEARNING_RATE` para `1e-4`
- Dataset pode ter ruído: revise alguns exemplos em `dataset/raw_pairs.jsonl`

---

## 📚 Referências

- [Unsloth](https://github.com/unslothai/unsloth) — engine de fine-tuning otimizado
- [TRL (SFTTrainer)](https://github.com/huggingface/trl) — Supervised Fine-tuning Trainer
- [QLoRA paper](https://arxiv.org/abs/2305.14314) — Dettmers et al. 2023
- [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) — modelo base recomendado
- [EvalPlus](https://github.com/evalplus/evalplus) — benchmarks HumanEval e MBPP
