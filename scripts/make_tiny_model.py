"""Create a tiny model directory with RANDOM weights and a toy tokenizer, for demos and smoke tests.

    python scripts/make_tiny_model.py weights/tiny
Needs only the core dependencies (no `transformers`). The text it generates is meaningless.
It exists so that the server, Docker image and API can be tried without downloading anything.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from llmengine.config import ModelConfig
from llmengine.presets import random_model

CHATML = (
    "{% for m in messages %}"
    "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "weights/tiny")
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tk.train_from_iterator(
        ["The quick brown fox jumps over the lazy dog. Hello, world! 12345 "] * 50, trainer
    )
    tk.save(str(out / "tokenizer.json"))
    cfg = ModelConfig(
        vocab_size=400, hidden_size=64, intermediate_size=128, num_layers=2, num_heads=4, num_kv_heads=2,
        head_dim=16, rope_theta=10000.0, max_position_embeddings=512, tie_word_embeddings=True,
    )  # fmt: skip
    model = random_model(cfg)
    # Hugging Face tensor names; the head is tied to the embedding, so it is not stored twice.
    state = {
        f"model.{k}": v.contiguous() for k, v in model.state_dict().items() if not k.startswith("lm_head")
    }
    save_file(state, str(out / "model.safetensors"))
    (out / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
                "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads,
                "num_key_value_heads": cfg.num_kv_heads, "head_dim": cfg.head_dim,
                "rms_norm_eps": cfg.rms_norm_eps, "rope_theta": cfg.rope_theta,
                "max_position_embeddings": cfg.max_position_embeddings, "tie_word_embeddings": True,
            }
        )
    )  # fmt: skip
    (out / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": CHATML, "eos_token": "<|im_end|>", "bos_token": ""})
    )
    print(f"wrote {out} (random weights; output text is meaningless)")


if __name__ == "__main__":
    main()
