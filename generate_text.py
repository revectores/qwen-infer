import argparse

import torch

from qwen import QwenTokenizer, SamplingParams, generate, load_model


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen2.5-0.5B")
    parser.add_argument("--prompt", action="append", dest="prompts", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    args = parser.parse_args()

    device = pick_device()
    print(f"Loading model on {device}...")
    tokenizer = QwenTokenizer(args.model_dir)
    model = load_model(args.model_dir, device=device)

    params = SamplingParams(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        greedy=args.temperature == 0.0,
    )
    outputs = generate(model, tokenizer, args.prompts, params, device=device)
    for prompt, output in zip(args.prompts, outputs):
        print("=" * 40)
        print(f"PROMPT: {prompt}")
        print(f"OUTPUT: {output}")
