import os
import re
import json
import yaml
import torch
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    set_seed,
)

PROMPT_TEMPLATE = """You are a clinical biomedical reasoning assistant.
Answer the following medical research question strictly with one of three choices: yes, no, or maybe.
Give a concise 2-sentence clinical justification, then end on a new line with exactly:
Final Answer: <yes/no/maybe>

Question: {question}
"""


def parse_label(text: str) -> str:
    match = re.search(r"Final Answer:\s*(yes|no|maybe)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower()
    fallback = re.findall(r"\b(yes|no|maybe)\b", text.lower())
    return fallback[-1] if fallback else "unknown"


def main(config_path: str = "configs/baseline_medrag.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["experiment"]["seed"])
    os.makedirs("results", exist_ok=True)

    # 1. Load 4-bit quantized model (fits cleanly on 15GB T4 GPU)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg["model"]["load_in_4bit"],
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model_id = cfg["model"]["name"]
    print(f"Loading {model_id} in 4-bit NF4...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()

    # 2. Load PubMedQA labeled split (question-only zero-shot evaluation)
    ds = load_dataset(cfg["dataset"]["hf_name"], cfg["dataset"]["subset"], split=cfg["dataset"]["split"])
    max_samples = cfg["dataset"]["max_samples"]
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    records, y_true, y_pred = [], [], []

    for row in tqdm(ds, desc="Evaluating Zero-Shot PubMedQA"):
        messages = [{"role": "user", "content": PROMPT_TEMPLATE.format(question=row["question"])}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=cfg["model"]["max_new_tokens"],
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_text = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        pred = parse_label(gen_text)
        gold = row["final_decision"].strip().lower()

        y_true.append(gold)
        y_pred.append(pred)

        records.append({
            "pubid": row["pubid"],
            "question": row["question"],
            "gold": gold,
            "pred": pred,
            "correct": pred == gold,
            "raw_output": gen_text,
        })

    # 3. Compute metrics
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=["yes", "no", "maybe"], average="macro", zero_division=0)
    unknown_rate = sum(p == "unknown" for p in y_pred) / len(y_pred)

    print(f"\n--- Zero-Shot Results ({len(y_true)} samples) ---")
    print(f"Accuracy    : {acc * 100:.2f}%")
    print(f"Macro-F1    : {macro_f1 * 100:.2f}%")
    print(f"Parse Error : {unknown_rate * 100:.2f}%")

    # 4. Save all predictions + error-audit CSV
    with open(cfg["output"]["pred_path"], "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    errors_df = pd.DataFrame([r for r in records if not r["correct"]])
    errors_df["failure_bucket"] = ""   # Fill manually during Step 4 audit
    errors_df.to_csv(cfg["output"]["error_audit_path"], index=False)
    print(f"Saved {len(errors_df)} error cases to {cfg['output']['error_audit_path']}")


if __name__ == "__main__":
    main()
