"""Show this Groq account's current limits and remaining quota for one model.

    uv run python scripts/groq_limits.py
    uv run python scripts/groq_limits.py --model qwen/qwen3.8-27b

Sends one tiny request (1 output token) and prints the x-ratelimit-* response headers:
requests per day (limit / remaining / reset) and tokens per minute. If the request is
refused with 429, prints the provider's full message instead.
"""

import argparse

from groq import Groq, RateLimitError

from third_umpire.config import get_settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=get_settings().llm_model)
    model = ap.parse_args().model
    client = Groq(api_key=get_settings().groq_api_key.get_secret_value(), max_retries=0)
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=model, messages=[{"role": "user", "content": "hi"}], max_tokens=1
        )
        print(model)
        for k, v in sorted(raw.headers.items()):
            if "ratelimit" in k or k == "retry-after":
                print(f"  {k}: {v}")
    except RateLimitError as e:
        print(f"{model}: refused with 429\n{e}")


if __name__ == "__main__":
    main()
