"""
02_finetune_qlora.py
====================
Fine-tuning com QLoRA usando Unsloth, otimizado para RTX 4060 8GB VRAM.
Treina o Qwen2.5-Coder-7B como especialista em Python.

Pré-requisitos:
  # Instalar Unsloth (com UV - recomendado):
  pip install uv
  uv venv unsloth_env --python 3.11
  source unsloth_env/bin/activate   # Linux
  # .\unsloth_env\Scripts\activate  # Windows

  uv pip install unsloth --torch-backend=auto
  uv pip install trl datasets transformers

Uso:
  python 02_finetune_qlora.py
  python 02_finetune_qlora.py --model qwen2.5-coder-7b --epochs 3 --max-steps 0
"""

import argparse
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuração de hardware — ajuste aqui se necessário
# ---------------------------------------------------------------------------
VRAM_GB         = 8       # RTX 4060
MAX_SEQ_LENGTH  = 2048    # tokens por amostra (2048 cabe bem nos 8GB)
LOAD_IN_4BIT    = True    # QLoRA — essencial para caber na VRAM
DTYPE           = None    # None = auto-detect (bfloat16 na RTX 4060)

# LoRA
LORA_R          = 16      # rank dos adaptadores (16 é bom equilíbrio)
LORA_ALPHA      = 16      # escala dos adaptadores (= r por padrão)
LORA_DROPOUT    = 0.05

# Treino
BATCH_SIZE              = 1     # RTX 4060: nunca passar de 2 com 7B
GRADIENT_ACCUM_STEPS    = 8     # batch efetivo = 1 × 8 = 8
WARMUP_STEPS            = 20
LEARNING_RATE           = 2e-4
WEIGHT_DECAY            = 0.01
LR_SCHEDULER            = "cosine"
SEED                    = 42

# Caminhos
DATASET_DIR     = Path("./dataset/hf_dataset")
OUTPUT_DIR      = Path("./outputs/lora_adapters")
MERGED_DIR      = Path("./outputs/merged_model")
GGUF_DIR        = Path("./outputs/gguf")

# Modelos disponíveis no Unsloth (pré-quantizados 4-bit = download mais rápido)
SUPPORTED_MODELS = {
    "qwen2.5-coder-7b": "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit",
    "qwen2.5-7b":       "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    "llama3.1-8b":      "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "phi3.5-mini":      "unsloth/Phi-3.5-mini-instruct-bnb-4bit",
    "mistral-7b":       "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
}


def load_model_and_tokenizer(model_key: str):
    from unsloth import FastLanguageModel

    model_name = SUPPORTED_MODELS.get(model_key, model_key)
    print(f"\n[1/5] Carregando modelo: {model_name}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )

    print(f"[2/5] Configurando adaptadores LoRA (r={LORA_R})")
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",  # 30% menos VRAM
        random_state=SEED,
        use_rslora=True,   # RS-LoRA: estabiliza treino com rank alto
    )

    # Mostra parâmetros treináveis
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"     Parâmetros treináveis: {trainable:,} ({100*trainable/total:.2f}% do total)")

    return model, tokenizer


def prepare_dataset(tokenizer, max_steps: int):
    from datasets import load_from_disk
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM

    print(f"\n[3/5] Preparando dataset: {DATASET_DIR}")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em {DATASET_DIR}\n"
            "Execute primeiro: python 01_generate_dataset.py"
        )

    # Aplica chat template do modelo
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")

    dataset = load_from_disk(str(DATASET_DIR))

    # Shuffle e split treino/validação
    dataset = dataset.shuffle(seed=SEED)
    split = dataset.train_test_split(test_size=0.05, seed=SEED)
    train_ds = split["train"]
    eval_ds  = split["test"]

    print(f"     Treino: {len(train_ds):,} | Validação: {len(eval_ds):,}")

    def format_conversations(examples):
        texts = tokenizer.apply_chat_template(
            examples["conversations"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": texts}

    train_ds = train_ds.map(format_conversations, batched=True)
    eval_ds  = eval_ds.map(format_conversations, batched=True)

    return train_ds, eval_ds, tokenizer


def train(model, tokenizer, train_ds, eval_ds, n_epochs: int, max_steps: int):
    from trl import SFTTrainer, SFTConfig
    from unsloth.chat_templates import train_on_responses_only

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Calcula steps se modo época for escolhido
    steps_per_epoch = len(train_ds) // (BATCH_SIZE * GRADIENT_ACCUM_STEPS)
    total_steps = max_steps if max_steps > 0 else steps_per_epoch * n_epochs

    print(f"\n[4/5] Iniciando treino")
    print(f"     Steps totais      : {total_steps:,}")
    print(f"     Batch efetivo     : {BATCH_SIZE * GRADIENT_ACCUM_STEPS}")
    print(f"     Learning rate     : {LEARNING_RATE}")
    print(f"     Checkpoints em    : {OUTPUT_DIR}")

    training_args = SFTConfig(
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUM_STEPS,
        warmup_steps=WARMUP_STEPS,
        max_steps=total_steps,
        learning_rate=LEARNING_RATE,
        fp16=False,           # RTX 4060: use bf16
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,   # mantém apenas os 3 melhores checkpoints
        optim="adamw_8bit",   # 8-bit optimizer = menos VRAM
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type=LR_SCHEDULER,
        seed=SEED,
        output_dir=str(OUTPUT_DIR),
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=True,         # empacota sequências curtas = +50% velocidade
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=training_args,
    )

    # Treina APENAS nas respostas do assistant (ignora loss no prompt do user)
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    # Mostra uso de VRAM antes de começar
    import torch
    if torch.cuda.is_available():
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"     VRAM disponível   : {vram_total:.1f} GB")

    result = trainer.train()

    print(f"\n     Treino concluído!")
    print(f"     Loss final     : {result.training_loss:.4f}")
    print(f"     Steps          : {result.global_step}")
    print(f"     Tempo total    : {result.metrics.get('train_runtime', 0)/3600:.1f}h")

    return trainer


def save_and_export(model, tokenizer, model_key: str):
    print(f"\n[5/5] Salvando modelo")

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    GGUF_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Salva adaptadores LoRA
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"     Adaptadores LoRA: {OUTPUT_DIR}")

    # 2. Merge + salva em float16 (para uso com transformers)
    model.save_pretrained_merged(
        str(MERGED_DIR),
        tokenizer,
        save_method="merged_16bit",
    )
    print(f"     Modelo merged   : {MERGED_DIR}")

    # 3. Exporta para GGUF Q4_K_M (para Ollama/llama.cpp)
    model.save_pretrained_gguf(
        str(GGUF_DIR / f"{model_key}"),
        tokenizer,
        quantization_method="q4_k_m",  # melhor equilíbrio qualidade/tamanho
    )
    print(f"     GGUF Q4_K_M    : {GGUF_DIR}")
    print(f"\n  Para usar no Ollama:")
    print(f"  ollama create python-expert -f {GGUF_DIR}/{model_key}/Modelfile")
    print(f"  ollama run python-expert")


def main(model_key: str, n_epochs: int, max_steps: int):
    model, tokenizer = load_model_and_tokenizer(model_key)
    train_ds, eval_ds, tokenizer = prepare_dataset(tokenizer, max_steps)
    trainer = train(model, tokenizer, train_ds, eval_ds, n_epochs, max_steps)
    save_and_export(model, tokenizer, model_key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning QLoRA com Unsloth")
    parser.add_argument(
        "--model",
        default="qwen2.5-coder-7b",
        choices=list(SUPPORTED_MODELS.keys()) + ["custom"],
        help="Modelo base a usar",
    )
    parser.add_argument("--epochs",    default=3,  type=int, help="Épocas de treino (ignorado se --max-steps > 0)")
    parser.add_argument("--max-steps", default=0,  type=int, help="Steps máximos (0 = usar épocas)")
    args = parser.parse_args()
    main(args.model, args.epochs, args.max_steps)
