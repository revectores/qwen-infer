"""Head-to-head timing of inference engines on the benchmark's own workload
files, on the same GPU. Engine-agnostic: each backend exposes
generate_batch(prompts, max_new_tokens) -> list[str] and gets identical
shapes to the scored suites:

  decode:  12 sharegpt prompts, batch 4, 128 new tokens (3 repeats, median)
  ttft:    8 bucketed prompts, batch 1, 1 new token (3 repeats each, median)
  serving: the 12-request stream in one batch, 96 new tokens (3 reps, median)

Chat template is applied identically (Qwen chat format, greedy, ignore EOS
where the engine allows it). Usage:
    python engine_faceoff.py ours|vllm
"""
import json
import statistics
import sys
import time

sys.path.insert(0, "/root/autodl-tmp/qwen-infer")

MODEL_DIR = "/root/autodl-tmp/qwen-infer/models/Qwen2.5-0.5B-Instruct"
DATA = "/root/autodl-tmp/qwen-infer/student_release/data"


def chat_wrap(tokenizer_like, text):
    return tokenizer_like.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)


class OursBackend:
    name = "ours (qwen-infer ttft-final)"

    def __init__(self):
        import importlib
        import torch
        from qwen.loader import load_model
        from qwen.tokenizer import QwenTokenizer
        from qwen.radix_cache import RadixCache
        self.G = importlib.import_module("qwen.generate")
        self.torch = torch
        self.model = load_model(MODEL_DIR, device="cuda", dtype=torch.float16)
        self.tok = QwenTokenizer(MODEL_DIR)
        pool = self.model.new_block_pool(num_blocks=16384, block_size=16, device="cuda")
        self.cache = RadixCache(pool)

    def generate_batch(self, prompts, max_new_tokens):
        chat = [chat_wrap(self.tok, p) for p in prompts]
        params = self.G.SamplingParams(max_new_tokens=max_new_tokens, greedy=True, ignore_eos=True)
        return self.G.generate(self.model, self.tok, chat, params, device="cuda", radix_cache=self.cache)

    def count_tokens(self, text):
        return len(self.tok.encode(text))

    def sync(self):
        self.torch.cuda.synchronize()


class VllmBackend:
    name = "vLLM"

    def __init__(self):
        import torch
        from vllm import LLM, SamplingParams
        self.torch = torch
        self.SamplingParams = SamplingParams
        self.llm = LLM(model=MODEL_DIR, dtype="float16", gpu_memory_utilization=0.55, enforce_eager=False)
        self.tok = self.llm.get_tokenizer()

    def generate_batch(self, prompts, max_new_tokens):
        chat = [
            self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        sp = self.SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=True)
        outs = self.llm.generate(chat, sp, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    def count_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def sync(self):
        self.torch.cuda.synchronize()


def load(name, limit=None):
    rows = [json.loads(l) for l in open(f"{DATA}/{name}")]
    return rows[:limit] if limit else rows


def timed(backend, prompts, max_new, reps=3):
    lat, toks = [], 0
    for _ in range(reps):
        backend.sync()
        t0 = time.perf_counter()
        outs = backend.generate_batch(prompts, max_new)
        backend.sync()
        lat.append(time.perf_counter() - t0)
        toks = sum(backend.count_tokens(o) for o in outs)
    return statistics.median(lat), toks


def main(which):
    backend = {"ours": OursBackend, "vllm": VllmBackend}[which]()
    print(f"=== {backend.name} ===")

    decode = load("public_decode_throughput.jsonl")
    total_t, total_tok = 0.0, 0
    for i in range(0, len(decode), 4):
        chunk = [r["prompt"] for r in decode[i : i + 4]]
        t, tok = timed(backend, chunk, 128)
        total_t += t
        total_tok += tok
    print(f"decode  (bs=4, 128 tok):   {total_tok/total_t:8.1f} tok/s   total={total_t:.2f}s")

    ttft_rows = load("public_ttft_prefill.jsonl")
    lats = []
    for r in ttft_rows:
        t, _ = timed(backend, [r["prompt"]], 1)
        lats.append(t)
    print(f"ttft    (bs=1, 1 tok):     avg={1000*statistics.mean(lats):8.1f} ms   p95={1000*sorted(lats)[-1]:.1f} ms")

    serving = load("public_serving_schedule.jsonl")
    t, tok = timed(backend, [r["prompt"] for r in serving], 96)
    print(f"serving (bs=12, 96 tok):   {tok/t:8.1f} tok/s   stream_latency={t:.3f}s")


if __name__ == "__main__":
    main(sys.argv[1])
