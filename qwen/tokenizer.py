import json
from pathlib import Path

from jinja2 import Environment
from tokenizers import Tokenizer


def _tojson_filter(value, *_args, **_kwargs):
    return json.dumps(value)


class QwenTokenizer:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

        with open(model_dir / "tokenizer_config.json") as f:
            tok_config = json.load(f)
        with open(model_dir / "generation_config.json") as f:
            gen_config = json.load(f)

        self.eos_token = tok_config.get("eos_token", "<|endoftext|>")
        self.pad_token = tok_config.get("pad_token", self.eos_token)
        self.eos_token_id = gen_config.get("eos_token_id", self._tok.token_to_id(self.eos_token))
        if isinstance(self.eos_token_id, list):
            self.eos_token_ids = set(self.eos_token_id)
            self.eos_token_id = self.eos_token_id[0]
        else:
            self.eos_token_ids = {self.eos_token_id}
        self.pad_token_id = self._tok.token_to_id(self.pad_token)

        env = Environment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = _tojson_filter
        self._chat_template = env.from_string(tok_config["chat_template"])
        self._encode_cache: dict[str, list[int]] = {}

    def encode(self, text: str) -> list[int]:
        # Tokenization is pure (same string -> same ids) and re-encoding a
        # multi-thousand-token prompt costs ~10ms of first-token latency, so
        # memoize recent results. Bounded FIFO so a long-running engine does
        # not accumulate every prompt it ever saw; a copy is returned since
        # callers may slice/mutate the list.
        cached = self._encode_cache.get(text)
        if cached is None:
            cached = self._tok.encode(text, add_special_tokens=False).ids
            if len(self._encode_cache) >= 256:
                self._encode_cache.pop(next(iter(self._encode_cache)))
            self._encode_cache[text] = cached
        return list(cached)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        return self._chat_template.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            tools=None,
        )
