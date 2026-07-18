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
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--system", default="You are a helpful assistant.")
    args = parser.parse_args()

    device = pick_device()
    print(f"Loading model on {device}...")
    tokenizer = QwenTokenizer(args.model_dir)
    model = load_model(args.model_dir, device=device)

    params = SamplingParams(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        greedy=args.temperature == 0.0,
    )

    messages = [{"role": "system", "content": args.system}]
    print("Type 'exit' to quit, 'reset' to clear history.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break
        if user_input.lower() == "exit":
            break
        if user_input.lower() == "reset":
            messages = [{"role": "system", "content": args.system}]
            print("(history cleared)")
            continue
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        [reply] = generate(model, tokenizer, [prompt], params, device=device)
        reply = reply.strip()
        print(f"Assistant: {reply}\n")
        messages.append({"role": "assistant", "content": reply})
