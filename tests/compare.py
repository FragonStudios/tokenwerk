import argparse
import json
import math
import re
import subprocess
import urllib.request

def item_list(count):
    return " ".join(f"Item {i} costs {i * 7 % 50} euros and weighs {i * 3 % 11} kilograms." for i in range(1, count + 1))


PROMPTS = {
    "english": "The capital of Austria is",
    "german": "Die wichtigsten Sehenswürdigkeiten in Linz sind",
    "code": "def quicksort(arr):\n",
    "chat": "<|im_start|>user\nExplain in three sentences what a GPU does.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "long": item_list(24),
    "longer": item_list(130),
}


def post(server, path, body):
    request = urllib.request.Request(server + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)



def chances_at_split(server, ids, tokens):
    body = {"prompt": ids, "n_predict": 1, "temperature": 0, "n_probs": 20, "cache_prompt": False}
    top = post(server, "/completion", body)["completion_probabilities"][0]["top_logprobs"]
    chances = {t["id"]: math.exp(t["logprob"]) for t in top}
    return " and ".join(f"{chances.get(token, 0):.1%}" for token in tokens)


def main():
    parser = argparse.ArgumentParser(description="Compare tokenwerk with a llama.cpp server on the same checkpoint")
    parser.add_argument("model_dir")
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--tokenwerk", default="target/release/tokenwerk")
    parser.add_argument("--max-new", type=int, default=200)
    args = parser.parse_args()
    for name, prompt in PROMPTS.items():
        ids = post(args.server, "/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
        body = {"prompt": ids, "n_predict": args.max_new, "temperature": 0, "top_k": 1, "return_tokens": True, "cache_prompt": False}
        reference = post(args.server, "/completion", body)
        command = [args.tokenwerk, args.model_dir, "--untuned", "--max-new", str(args.max_new), "--ids", ",".join(map(str, ids))]
        output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        ours = [int(v) for v in re.search(r"^ids (.*)$", output, re.M)[1].split(",")]
        theirs = reference["tokens"]
        length = min(len(ours), len(theirs))
        same = next((i for i in range(length) if ours[i] != theirs[i]), length)
        timing = reference["timings"]
        print(f"{name}: {same}/{length} tokens equal | llama.cpp prompt {timing['prompt_per_second']:.0f}, output {timing['predicted_per_second']:.1f} tok/s | tokenwerk {re.search(r'^prompt .*$', output, re.M)[0]}")
        if same < length:
            chances = chances_at_split(args.server, ids + theirs[:same], (theirs[same], ours[same]))
            print(f"  splits where llama.cpp gives its own token and tokenwerk's {chances}")


main()
