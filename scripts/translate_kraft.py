import os
import torch
import json
from pathlib import Path
from unsloth import FastLanguageModel
from cyclellm.config import Config
from cyclellm.models import load_model
from cyclellm.generation.translation import translate_text_batch

# --- [A100 최적화] TF32 활성화 ---
if torch.cuda.is_available():
    torch.set_float32_matmul_precision('high')

source_texts = [
    "Kraft Heinz has all but owned the supermarket macaroni-and-cheese aisle for decades. So when the first boxes of an upscale brand called Goodles landed on store shelves in 2022, the company wasn’t especially worried.",
    "A call went out in the Chicago headquarters to try it out. Employees bought a few boxes, cooked up the gooey meals in a corporate kitchen and dug in. The verdict: Goodles “Cheddy Mac” tasted good. Other flavors, the testers decided, needed work. The noodle texture was a bit iffy.",
    "Kraft Heinz employees said the market-leading product was due for an upgrade, but with $1 billion worth of it selling every year, executives weren’t in a hurry. Deliberations stretched on for years: More protein? New flavors? More cheese? Goodles has now gobbled up 6% of the U.S. mac-and-cheese market, while Kraft Mac & Cheese is down to 39%, from 45% in 2022, according to data from market-research firm Circana.",
    "When Kraft and Heinz, two of the biggest names in American food, merged in 2015, the combined company was supposed to breathe new life into old brands. Instead, years of cost cutting, underinvestment and corporate chaos left Kraft Heinz’s $26 billion food empire—home to bedrock brands like Heinz’s Tomato Ketchup, Philadelphia Cream Cheese and Kool-Aid—vulnerable to both buzzier premium ones and cheaper supermarket knockoffs.",
    "Kraft Heinz sales have dropped for eight straight quarters. In September, the company said it would split in two, undoing the 2015 deal. Tensions flared in the company’s upper ranks. Many employees were uncertain who was calling the shots and which company they would end up working for, sowing further chaos. On Jan. 1, the company replaced its chief executive, Carlos Abrams-Rivera, with veteran food-company executive Steve Cahillane.",
    "Big food companies are under siege, buffeted in recent years by heightened scrutiny of processed foods, consumer anger over soaring grocery bills and the growing popularity of weight-loss drugs. Kraft Heinz executives face a dilemma: Fiddle with flagship products and risk losing loyal customers, or stick with old formulas that don’t interest younger shoppers."
]

def load_checkpoint_to_model(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint))
    lora_state_dict = {k: v for k, v in state_dict.items() if "lora_" in k}
    model.load_state_dict(lora_state_dict, strict=False)
    return model

def main():
    config = Config()
    checkpoint_dir = Path("checkpoints")
    print("📖 Loading Base Model...")
    model, tokenizer = load_model(config)
    FastLanguageModel.for_inference(model)
    eval_results = {}
    checkpoints_to_eval = [("base", None)] + [(i, checkpoint_dir / f"iter_{i}.pt") for i in range(1, 20)]

    for version, path in checkpoints_to_eval:
        print(f"\n🚀 Evaluating: {version}")
        if path and path.exists():
            model = load_checkpoint_to_model(model, path)
        elif path and not path.exists():
            print(f"⚠️ Skip: {path} not found.")
            continue

        translated = translate_text_batch(
            model, tokenizer, source_texts, 'en->ko',
            temperature=0.7, config=config, batch_size=len(source_texts)
        )
        full_translation = "\n\n".join([res['output_text'] for res in translated])
        eval_results[f"iter_{version}"] = full_translation
        print(f"✅ {version} Translation Completed.")

    output_path = "logs/kraft_heinz_eval_results.json"
    os.makedirs("logs", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, ensure_ascii=False, indent=2)
    print(f"\n✨ All evaluations saved to {output_path}")

if __name__ == "__main__":
    main()