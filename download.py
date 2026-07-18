import argparse

from huggingface_hub import snapshot_download

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--out-dir", default="models/Qwen2.5-0.5B")
    args = parser.parse_args()

    path = snapshot_download(args.repo_id, local_dir=args.out_dir)
    print(f"Downloaded to {path}")
