"""Generate a short LoafRBX response."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import LoafGRU, ModelConfig
from .tokenizer import ASSISTANT_ID, BOS_ID, EOS_ID, USER_ID, decode, encode


def load_model(path: Path, device: torch.device) -> tuple[LoafGRU, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = LoafGRU(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def generate(
    model: LoafGRU,
    checkpoint: dict,
    prompt: str,
    max_new_tokens: int = 24,
    temperature: float = 0.6,
    top_k: int = 40,
    seed: int = 7,
) -> str:
    vocabulary = checkpoint["vocabulary"]
    tokens = checkpoint["tokens"]
    prompt_ids = encode(prompt, vocabulary)[-48:]
    prefix = torch.tensor([[BOS_ID, USER_ID, *prompt_ids, ASSISTANT_ID]], device=next(model.parameters()).device)
    generator = torch.Generator(device=prefix.device).manual_seed(seed)
    output_ids: list[int] = []
    with torch.no_grad():
        logits, hidden = model(prefix)
        current = logits[:, -1, :]
        for _ in range(max_new_tokens):
            scaled = current / max(0.05, temperature)
            values, indices = torch.topk(scaled, min(top_k, scaled.shape[-1]), dim=-1)
            probabilities = torch.softmax(values, dim=-1)
            selected = torch.multinomial(probabilities, 1, generator=generator)
            token_id = int(indices.gather(-1, selected).item())
            if token_id == EOS_ID:
                break
            output_ids.append(token_id)
            step = torch.tensor([[token_id]], device=prefix.device)
            next_logits, hidden = model(step, hidden)
            current = next_logits[:, -1, :]
    return decode(output_ids, tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", type=Path, default=Path("models/loafrbx/model.pt"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, checkpoint = load_model(args.model, device)
    print(generate(model, checkpoint, args.prompt, seed=args.seed))


if __name__ == "__main__":
    main()
