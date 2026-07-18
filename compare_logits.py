import argparse

import torch
from transformers import AutoModelForCausalLM

from qwen import QwenTokenizer, load_model
from qwen.block_manager import BlockTable


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.inference_mode()
def get_our_logits(model, tokenizer, ids, device):
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    positions = torch.arange(len(ids), device=device).unsqueeze(0)
    pool = model.new_block_pool(num_blocks=(len(ids) // 16 + 2), device=device)
    table = BlockTable(pool.block_size)
    table.reserve(pool, len(ids))
    logits = model(input_ids, positions, "prefill", pool, [table], last_only=False)
    table.length = len(ids)
    return logits[0]  # (seq, vocab)


@torch.inference_mode()
def get_hf_logits(hf_model, ids, device):
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    out = hf_model(input_ids)
    return out.logits[0]  # (seq, vocab)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen2.5-0.5B")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    args = parser.parse_args()

    device = pick_device()
    dtype = getattr(torch, args.dtype)
    print(f"device={device} dtype={dtype}")

    tokenizer = QwenTokenizer(args.model_dir)
    ids = tokenizer.encode(args.prompt)
    print(f"prompt={args.prompt!r} -> {len(ids)} tokens")

    print("Loading our model...")
    our_model = load_model(args.model_dir, device=device, dtype=dtype)
    print("Loading HF transformers model...")
    hf_model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=dtype).to(device).eval()

    our_logits = get_our_logits(our_model, tokenizer, ids, device).float()
    hf_logits = get_hf_logits(hf_model, ids, device).float()

    assert our_logits.shape == hf_logits.shape, (our_logits.shape, hf_logits.shape)

    diff = (our_logits - hf_logits).abs()
    print(f"\nlogits shape: {tuple(our_logits.shape)}")
    print(f"max abs diff:  {diff.max().item():.6g}")
    print(f"mean abs diff: {diff.mean().item():.6g}")

    our_top = our_logits.argmax(dim=-1)
    hf_top = hf_logits.argmax(dim=-1)
    match = (our_top == hf_top).float().mean().item()
    print(f"argmax token match rate across positions: {match * 100:.2f}%")

    # Compare next-token distribution at the final position specifically
    our_next = our_logits[-1]
    hf_next = hf_logits[-1]
    our_next_id = our_next.argmax().item()
    hf_next_id = hf_next.argmax().item()
    print(f"\nnext-token prediction (our):  {our_next_id} -> {tokenizer.decode([our_next_id])!r}")
    print(f"next-token prediction (hf):   {hf_next_id} -> {tokenizer.decode([hf_next_id])!r}")

    cos_sim = torch.nn.functional.cosine_similarity(our_next.unsqueeze(0), hf_next.unsqueeze(0)).item()
    print(f"cosine similarity of final-position logits: {cos_sim:.6f}")
