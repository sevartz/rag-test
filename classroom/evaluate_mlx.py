"""Reproduce the local comparison on Apple Silicon with mlx-lm 0.32.2."""
import json

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from book_rag import ROOT, index_book
from rag import Generator, evaluate


class LocalGenerator(Generator):
    model = "mlx-community/Qwen2.5-3B-Instruct-4bit"

    def __init__(self):
        self.weights, self.tokenizer = load(self.model)

    def generate(self, messages, max_tokens=125):
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return generate(
            self.weights, self.tokenizer, prompt=prompt,
            max_tokens=max_tokens, sampler=make_sampler(temp=0),
        ).strip()


if __name__ == "__main__":
    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    evaluate(LocalGenerator(), index_book(ROOT / "book.md"), cases, ROOT / "evaluation.jsonl")
