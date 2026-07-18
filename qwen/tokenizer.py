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

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        return self._chat_template.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            tools=None,
        )
