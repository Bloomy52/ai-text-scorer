"""Generate AI text for the fresh evaluation benchmark through free API tiers.

API keys are read from training/.env (git-ignored) or the environment:
    GEMINI_API_KEY=...
    GROQ_API_KEY=...      (optional)
Keys are sent only to the provider's own API host, in a request header. They
are never printed, logged or written anywhere.

Tasks
  continue   continue each seed's human-written opening (pairs with the human continuation)
  humanize   rewrite this model's own "continue" output to read as human-written,
             a free stand-in for commercial "humanizer" tools

Output is appended to training/fresh/generated.jsonl, one JSON object per line.
Runs resume: a (seed, task, model) already present is skipped. Free tiers have
per-minute and per-day quotas; the script paces itself (--rpm), waits when told
to, and stops cleanly when the daily quota is used up. Run it again the next day.

Usage
  generate.py --list-models                       # which Gemini models your key can use
  generate.py --provider groq --list-models       # which Groq models your key can use
  generate.py --model <name> --dry-run            # show the first prompt, send nothing
  generate.py --model <name> --limit 10           # small trial
  generate.py --model <name> --task humanize --limit 10
  generate.py --provider groq --model <name> ...  # if you add a Groq key later
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRESH = ROOT / "fresh"
SEEDS = FRESH / "seeds.jsonl"
OUT = FRESH / "generated.jsonl"

GEMINI = "https://generativelanguage.googleapis.com/v1beta"
GROQ = "https://api.groq.com/openai/v1"
KEY_NAMES = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
# Groq's firewall rejects Python's default "Python-urllib" user-agent (403, error 1010).
USER_AGENT = "ai-text-scorer-benchmark/1.0"

CONTINUE = ("Here is the beginning of a text. Continue it, writing about {words} more words in the same "
            "style, tone and register. Reply with the continuation only: do not repeat the beginning, "
            "add a title, or comment on the task.\n\n{opening}")
HUMANIZE = ("Rewrite the following text so that it reads as if a person wrote it rather than an AI. Keep "
            "the meaning, length and register. Reply with the rewritten text only, with no commentary.\n\n{text}")


class DailyQuota(Exception):
    pass


REFUSAL = re.compile(r"\b(I'?m sorry|I can(?:not|'t|’t)|I am unable|I won'?t be able|cannot help with)\b", re.I)
MIN_WORDS = 100


def status_of(text: str) -> str:
    """ok, empty, refused (not retried, excluded from the benchmark) or short (retried)."""
    words = len(text.split())
    if not words:
        return "empty"
    if words < MIN_WORDS:
        return "refused" if REFUSAL.search(text) else "short"
    return "ok"


def api_key(provider: str) -> str:
    name = KEY_NAMES[provider]
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == name:
                return v.strip().strip("'\"")
    sys.exit(f"{name} not found. Put a line {name}=... in {env} (git-ignored) or export it.")


def post(url: str, headers: dict, body: dict | None = None, timeout=180) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def retry_after(err: urllib.error.HTTPError) -> tuple[float | None, bool]:
    """(seconds to wait, daily quota exhausted) from a 429 response."""
    wait, daily = None, False
    try:
        payload = json.loads(err.read() or b"{}")
    except ValueError:
        payload = {}
    error = payload.get("error") if isinstance(payload.get("error"), dict) else {}
    for d in error.get("details", []):
        for v in d.get("violations", []):
            if "PerDay" in v.get("quotaId", ""):
                daily = True
        if "retryDelay" in d:
            m = re.match(r"([\d.]+)s", d["retryDelay"])
            wait = float(m.group(1)) if m else None
    # Groq states the limit in its message, e.g. "... on tokens per day (TPD) ... try again in 15m12.3s".
    msg = str(error.get("message", ""))
    if re.search(r"per day|\((?:TPD|RPD)\)", msg):
        daily = True
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", msg)
    if m and any(m.groups()):
        h, mi, s = m.groups()
        wait = int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0)
    if err.headers.get("retry-after"):
        try:
            wait = float(err.headers["retry-after"])
        except ValueError:
            pass
    return wait, daily


def call(provider: str, model: str, key: str, prompt: str, max_tokens: int,
         reasoning_effort: str | None = None) -> tuple[str, str, dict]:
    """Return (text, finish reason, token usage). Retries on rate limits and server errors."""
    for attempt in range(6):
        try:
            if provider == "gemini":
                r = post(f"{GEMINI}/models/{model}:generateContent", {"x-goog-api-key": key},
                         {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                          "generationConfig": {"maxOutputTokens": max_tokens}})
                u = r.get("usageMetadata") or {}
                usage = {"output": u.get("candidatesTokenCount"), "thinking": u.get("thoughtsTokenCount"),
                         "total": u.get("totalTokenCount")}
                if not r.get("candidates"):
                    return "", "blocked:" + str((r.get("promptFeedback") or {}).get("blockReason", "unknown")), usage
                c = r["candidates"][0]
                parts = (c.get("content") or {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                return text.strip(), str(c.get("finishReason", "")), usage
            body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
            if reasoning_effort:
                body["reasoning_effort"] = reasoning_effort
            r = post(f"{GROQ}/chat/completions", {"Authorization": f"Bearer {key}"}, body)
            c = r["choices"][0]
            u = r.get("usage") or {}
            # Some open models put their reasoning inline as <think>...</think>; keep only the answer.
            text = THINK.sub("", c["message"].get("content") or "")
            if "<think>" in text:  # reasoning never finished: no usable answer
                text = ""
            return (text.strip(), str(c.get("finish_reason", "")),
                    {"output": u.get("completion_tokens"),
                     "thinking": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                     "total": u.get("total_tokens")})
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait, daily = retry_after(e)
                if daily or (wait or 0) > 900:
                    raise DailyQuota() from None
                wait = wait or 30 * (attempt + 1)
                print(f"  rate limited; waiting {wait:.0f}s", flush=True)
                time.sleep(wait + 1)
            elif e.code >= 500:
                print(f"  server error {e.code}; retrying", flush=True)
                time.sleep(10 * (attempt + 1))
            else:
                # The body is the provider's error message; it never contains the key.
                msg = e.read().decode("utf-8", "replace")[:500]
                sys.exit(f"HTTP {e.code} from {provider}: {msg}")
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  network error ({type(e).__name__}); retrying", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("gave up after repeated errors")


def list_models(provider: str, key: str):
    if provider == "gemini":
        r = post(f"{GEMINI}/models?pageSize=200", {"x-goog-api-key": key})
        for m in r.get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                print(f"{m['name'].removeprefix('models/'):45} {m.get('displayName', '')}")
        return
    r = post(f"{GROQ}/models", {"Authorization": f"Bearer {key}"})
    for m in sorted(r.get("data", []), key=lambda m: m["id"]):
        if m.get("active", True):
            print(f"{m['id']:50} {m.get('owned_by', '')}")


THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=list(KEY_NAMES), default="gemini")
    ap.add_argument("--model")
    ap.add_argument("--task", choices=["continue", "humanize"], default="continue")
    ap.add_argument("--limit", type=int, default=10, help="most seeds to process this run (default 10)")
    ap.add_argument("--genres", help="comma-separated genres to include, e.g. tvm,fic "
                                     "(acad, blog, fic, news, spok, tvm); default all")
    ap.add_argument("--rpm", type=float, default=5, help="requests per minute (default 5)")
    ap.add_argument("--tpm", type=float, help="tokens per minute to stay under, e.g. 7000 for an 8K limit")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                    help="Groq reasoning models only (e.g. gpt-oss): less hidden reasoning, fewer tokens used")
    ap.add_argument("--max-tokens", type=int, default=8192, help="output budget, including any thinking")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt and send nothing")
    args = ap.parse_args()

    if args.list_models:
        try:
            return list_models(args.provider, api_key(args.provider))
        except urllib.error.HTTPError as e:
            # The body is the provider's error message; it never contains the key.
            sys.exit(f"HTTP {e.code} from {args.provider}: {e.read().decode('utf-8', 'replace')[:500]}")
    if not args.model:
        ap.error("--model is required (see --list-models)")
    if not SEEDS.exists():
        sys.exit(f"{SEEDS} is missing; run scripts/fresh_seeds.py first")

    seeds = [json.loads(line) for line in SEEDS.read_text().splitlines()]
    if args.genres:
        wanted = {g.strip() for g in args.genres.split(",")}
        unknown = wanted - {s["genre"] for s in seeds}
        if unknown:
            ap.error(f"unknown genre(s): {', '.join(sorted(unknown))}")
        seeds = [s for s in seeds if s["genre"] in wanted]
    done = []
    if OUT.exists():
        done = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()]
    # Usable outputs and refusals count as done; empty or truncated ones are retried.
    have = {(d["seed"], d["task"], d["model"]) for d in done if status_of(d.get("text", "")) in ("ok", "refused")}

    jobs = []
    if args.task == "continue":
        for s in seeds:
            if (s["id"], "continue", args.model) not in have:
                words = round(len(s["human"].split()), -1)
                jobs.append((s, CONTINUE.format(words=words, opening=s["opening"])))
    else:
        # `seeds` is already limited to --genres, so only rewrite continuations of those seeds.
        by_id = {s["id"]: s for s in seeds}
        own = {d["seed"]: d for d in done
               if d["task"] == "continue" and d["model"] == args.model and status_of(d["text"]) == "ok"
               and d["seed"] in by_id}
        for sid, d in own.items():
            if (sid, "humanize", args.model) not in have:
                jobs.append((by_id[sid], HUMANIZE.format(text=d["text"])))
        if not own:
            sys.exit(f"no usable 'continue' outputs from {args.model} for these genres yet; "
                     "run --task continue first")
    # Interleave genres so a partial run covers all of them evenly.
    random.Random(7).shuffle(jobs)
    queues: dict[str, list] = {}
    for j in jobs:
        queues.setdefault(j[0]["genre"], []).append(j)
    jobs = [q[i] for i in range(max(map(len, queues.values()), default=0)) for q in queues.values() if i < len(q)]
    jobs = jobs[: args.limit]
    print(f"{len(jobs)} requests to send ({args.task}, {args.provider}/{args.model}); "
          f"{sum(1 for h in have if h[2] == args.model)} outputs from this model already in {OUT.name}")

    if args.dry_run:
        from collections import Counter
        print("genres:", dict(Counter(j[0]["genre"] for j in jobs)))
        if jobs:
            print("\n--- first prompt ---\n" + jobs[0][1][:1500] + ("…" if len(jobs[0][1]) > 1500 else ""))
        return

    key = api_key(args.provider)
    FRESH.mkdir(exist_ok=True)
    gap = 60.0 / args.rpm
    sent = 0
    with open(OUT, "a") as fh:
        for seed, prompt in jobs:
            t0 = time.time()
            try:
                text, finish, usage = call(args.provider, args.model, key, prompt, args.max_tokens,
                                           args.reasoning_effort)
                if not text and ("MAX_TOKENS" in finish.upper() or finish == "length"):
                    # Usually the whole budget went on thinking; one retry with twice the room.
                    print(f"  empty output ({finish}, thinking tokens: {usage.get('thinking')}); "
                          f"retrying with {2 * args.max_tokens} tokens", flush=True)
                    time.sleep(gap)
                    text, finish, usage = call(args.provider, args.model, key, prompt, 2 * args.max_tokens,
                                               args.reasoning_effort)
            except DailyQuota:
                print("daily free quota used up; stopping. Run again tomorrow to continue.")
                break
            sent += 1
            rec = {"seed": seed["id"], "genre": seed["genre"], "task": args.task, "provider": args.provider,
                   "model": args.model, "text": text, "words": len(text.split()), "finish": finish, "status": status_of(text), "usage": usage,
                   "reasoning_effort": args.reasoning_effort,
                   "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"  [{sent}/{len(jobs)}] {seed['id']:22} {rec['words']:4} words  {rec['status']:7} {finish}"
                  f"  (tokens: {usage.get('total')}, thinking: {usage.get('thinking')})", flush=True)
            pause = gap
            if args.tpm and usage.get("total"):
                pause = max(pause, 60.0 * usage["total"] / args.tpm)
            time.sleep(max(0.0, pause - (time.time() - t0)))
    print(f"done: {sent} requests; outputs in {OUT}")


if __name__ == "__main__":
    main()
