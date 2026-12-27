# -*- coding: utf-8 -*-
"""
Generate large volumes of diverse modern-Hebrew sentences via the OpenAI
**Batch API** (50% cheaper, async). Seed-conditioned prompts use SYSTEMATIC,
non-overlapping word coverage from seed_words.txt so the corpus spans as much
of the vocabulary as possible.

Output sentences are Hebrew letters + spaces only (no digits/punctuation),
<= MAX_WORDS words -- cleaned on parse. Final corpus -> sentences_llm2.txt.

Requires:  pip install openai
Auth:      export OPENAI_API_KEY=sk-...

Workflow:
    python openai_batch_sentences.py build --target 1000000
    python openai_batch_sentences.py run
    python openai_batch_sentences.py status
    python openai_batch_sentences.py fetch


WHY THIS IS CHUNKED (the token_limit_exceeded failure)
------------------------------------------------------
Everything here goes through the Batch API -- never synchronous calls. But
OpenAI enforces a per-organization "enqueued tokens" cap per model, counted
across all *in-progress* batch jobs at once (e.g. 2,000,000 for gpt-4.1-nano).
Enqueued tokens for a request = prompt_tokens + max_tokens (the reservation,
not actual usage).

A single 50,000-request batch blows past that cap, so OpenAI rejects the whole
job up front: status=failed, 0/0 processed, error code token_limit_exceeded.

The fix is NOT to stop using batch mode. It's to submit the same work as
several smaller batch jobs, one at a time, waiting for each to drain before
enqueuing the next. Every request still gets the batch discount.


MINIMISING THE NUMBER OF API REQUESTS
-------------------------------------
Total batch requests = ceil(target_sentences / sents_per_prompt).

Raising --sents-per-prompt is the single biggest lever, and it also cuts cost,
because the ~300-token instruction prompt is re-sent once per request:

    sents/prompt   requests for 1M   prompt tokens re-sent
        20            50,000              ~15.0M
        40            25,000               ~7.5M
        50            20,000               ~6.0M

Output tokens are ~the same either way, so fewer/larger requests is strictly
cheaper on the prompt side. The trade-off is quality: very long completions
tend to drift and repeat themselves more, and risk hitting max_tokens and
truncating the final line. 40-50 is a reasonable sweet spot; test before
committing to a full run.

max_tokens is auto-derived from sents_per_prompt (EST_TOKENS_PER_SENTENCE with
slack) unless you pass --max-tokens explicitly.
"""

import os
import re
import json
import time
import math
import random
import argparse
import glob

# ── generation parameters ──────────────────────────────────────────────────────
MODEL            = "gpt-4.1-nano"
TARGET_SENTENCES = 1_000_000
SENTS_PER_PROMPT = 40      # raise to cut request count; see docstring
MAX_WORDS        = 12      # drop sentences longer than this
TEMPERATURE      = 1.0
SEED             = 42

# Hebrew tokenises poorly in GPT tokenizers; a <=10-word line runs ~25-35 tokens.
EST_TOKENS_PER_SENTENCE = 32
TOKEN_SLACK = 1.25         # headroom so the last line isn't truncated

# ── batch chunking / rate-limit parameters ─────────────────────────────────────
ENQUEUED_TOKEN_LIMIT = 2_000_000   # your org cap; the error message states it
EST_PROMPT_TOKENS = 320            # instructions + seed words, overestimated
SAFETY_FRACTION = 0.8              # leave room for other jobs in the org

BATCH_INPUT_GLOB = "batch3_input_*.jsonl"
BATCH_INPUT_PREFIX = "batch3_input"
BATCH_IDS_FILE = "batch3_ids.json"
FETCHED_FILE = "fetched3_chunks.json"
MANIFEST_FILE = "batch3_manifest.json"
OUT_SENTENCES = "sentences_llm3.txt"

TOPICS = [
    "חדשות ואקטואליה", "מדע וטבע", "טכנולוגיה ומחשבים", "ספורט", "בישול ואוכל",
    "טיולים ונופש", "היסטוריה", "אמנות ותרבות", "חינוך ולימודים", "בריאות ורפואה",
    "כלכלה ועסקים", "משפחה וחיי היומיום", "מזג אוויר ואקלים", "בעלי חיים",
    "מוזיקה וקולנוע", "פוליטיקה וחברה", "ספרות ושירה", "תחבורה ותנועה",
]
REGISTERS = ["יומיומי ופשוט", "תיאורי", "רשמי", "סיפורי", "עיתונאי", "שיחתי"]

# The renderable alphabet, not an arbitrary choice: letter-scan-extractor captured
# exactly these 12 punctuation marks from the collection form, so anything else cannot
# be drawn by the participant fonts and would be silently dropped at render time.
#   ! ( ) , - . / : ; ?  plus the HEBREW geresh U+05F3 and gershayim U+05F4
PUNCT = "!(),-./:;?\u05f3\u05f4"
ALLOWED = re.compile(r"[^א-ת0-9" + re.escape(PUNCT) + r" ]+")
MULTISPACE = re.compile(r"\s+")

# The form collects the Hebrew marks, not the ASCII/typographic quotes the model will
# actually emit, so fold them -- the same substitution render_text.py applies.
FOLD = {
    '"': "\u05f4", "\u201c": "\u05f4", "\u201d": "\u05f4", "\u201e": "\u05f4",
    "'": "\u05f3", "\u2018": "\u05f3", "\u2019": "\u05f3",
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
}
SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?)])")
SPACE_AFTER_OPEN = re.compile(r"\(\s+")


def make_prompt(words, topic, register, sents_per_prompt):
    return (
        f"כתוב {sents_per_prompt} משפטים שונים בעברית.\n"
        f"דרישות מחייבות:\n"
        f"- כל משפט עד {MAX_WORDS} מילים בלבד.\n"
        f"- השתמש בסימני פיסוק באופן טבעי: . , ? ! : ; - ( ) ׳ ״\n"
        f"- שלב מספרים וספרות בחלק מהמשפטים (למשל שנים, כמויות, מחירים).\n"
        f"- ללא ניקוד וללא אותיות לועזיות כלל.\n"
        f"- אך ורק אותיות עבריות, ספרות, סימני פיסוק ורווחים.\n"
        f"- נושא: {topic}. סגנון: {register}.\n"
        f"- שלב באופן טבעי את המילים: {', '.join(words)}.\n"
        f"- כל המשפטים חייבים להיות שונים זה מזה.\n"
        f"- משפט אחד בכל שורה, ללא מספור וללא תבליטים."
    )


def derive_max_tokens(sents_per_prompt):
    return int(sents_per_prompt * EST_TOKENS_PER_SENTENCE * TOKEN_SLACK)


def derive_chunk_size(token_limit, max_tokens):
    """Requests per batch job that stay under the org enqueued-token cap."""
    per_request = EST_PROMPT_TOKENS + max_tokens
    return max(1, int((token_limit * SAFETY_FRACTION) // per_request))


# ── build ──────────────────────────────────────────────────────────────────────
def cmd_build(args):
    with open(args.seed_file, encoding="utf-8") as f:
        seed_words = [w.strip() for w in f if w.strip()]
    if not seed_words:
        raise SystemExit(f"{args.seed_file} is empty")

    rng = random.Random(SEED)
    rng.shuffle(seed_words)

    sents_per_prompt = args.sents_per_prompt
    max_tokens = args.max_tokens or derive_max_tokens(sents_per_prompt)
    n_prompts = math.ceil(args.target / sents_per_prompt)

    # Auto-size words/prompt so the whole seed bank still gets covered even
    # though there are now fewer prompts. Capped so prompts stay short.
    bank = len(set(seed_words))
    if args.words_per_prompt:
        words_per_prompt = args.words_per_prompt
    else:
        words_per_prompt = min(8, max(3, math.ceil(bank / n_prompts)))

    need = n_prompts * words_per_prompt
    if need > len(seed_words):
        extra = []
        while len(seed_words) + len(extra) < need:
            pool_ = seed_words[:]
            rng.shuffle(pool_)
            extra.extend(pool_)
        seed_words = seed_words + extra
    pool = seed_words[:need]

    chunk_size = args.chunk_size or derive_chunk_size(args.token_limit, max_tokens)
    n_chunks = math.ceil(n_prompts / chunk_size)

    for old in glob.glob(BATCH_INPUT_GLOB):
        os.remove(old)
    for stale in (BATCH_IDS_FILE,):
        if os.path.exists(stale):
            os.remove(stale)

    written = 0
    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, n_prompts)
        chunk_path = f"{BATCH_INPUT_PREFIX}_{chunk_idx:04d}.jsonl"
        with open(chunk_path, "w", encoding="utf-8") as out:
            for i in range(start, end):
                words = pool[i * words_per_prompt:(i + 1) * words_per_prompt]
                topic = TOPICS[i % len(TOPICS)]
                register = REGISTERS[(i // len(TOPICS)) % len(REGISTERS)]
                req = {
                    "custom_id": f"p-{i:07d}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": args.model,
                        "messages": [{"role": "user",
                                      "content": make_prompt(words, topic, register, sents_per_prompt)}],
                        "temperature": TEMPERATURE,
                        "max_tokens": max_tokens,
                    },
                }
                out.write(json.dumps(req, ensure_ascii=False) + "\n")
                written += 1

    manifest = {
        "model": args.model, "target": args.target,
        "sents_per_prompt": sents_per_prompt, "max_tokens": max_tokens,
        "words_per_prompt": words_per_prompt, "n_prompts": written,
        "chunk_size": chunk_size, "n_chunks": n_chunks,
        "token_limit": args.token_limit,
        "est_tokens_per_chunk": (EST_PROMPT_TOKENS + max_tokens) * chunk_size,
    }
    with open(MANIFEST_FILE, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"BATCH REQUESTS: {written:,}  ({sents_per_prompt} sentences each "
          f"-> ~{written*sents_per_prompt:,} raw sentences, target {args.target:,})")
    print(f"  split into {n_chunks} batch job(s) of <= {chunk_size:,} requests")
    print(f"  max_tokens={max_tokens} | est. {manifest['est_tokens_per_chunk']:,} "
          f"enqueued tokens per job (cap {args.token_limit:,}, using {SAFETY_FRACTION:.0%})")
    print(f"  words/prompt={words_per_prompt} | seed bank {bank:,} unique, "
          f"{len(set(pool)):,} used")
    if manifest["est_tokens_per_chunk"] > args.token_limit:
        print("  !! WARNING: estimated tokens exceed the cap; lower --chunk-size")


# ── estimate ───────────────────────────────────────────────────────────────────
# Batch-discounted rates, USD per 1M tokens. Verify against
# https://openai.com/api/pricing/ -- these change.
BATCH_PRICES = {
    # batch = half the standard rate. Verify at developers.openai.com/api/docs/pricing
    "gpt-4.1-nano": (0.05,  0.20),    # std 0.10 / 0.40
    "gpt-5-nano":   (0.025, 0.20),    # std 0.05 / 0.40  -- reasoning model, see note
    "gpt-5.4-nano": (0.10,  0.625),   # std 0.20 / 1.25  -- reasoning model, see note
    "gpt-4.1-mini": (0.20,  0.80),
    "gpt-4o-mini":  (0.075, 0.30),
    "gpt-4.1":      (1.00,  4.00),
}

# GPT-5-family nanos bill reasoning tokens as OUTPUT tokens. For this workload
# reasoning is pure waste, so pin it off if you use one of them.
REASONING_MODELS = ("gpt-5-nano", "gpt-5.4-nano")


def cmd_estimate(args):
    if not os.path.exists(MANIFEST_FILE):
        raise SystemExit(f"{MANIFEST_FILE} missing; run `build` first")
    m = json.load(open(MANIFEST_FILE))
    model = args.model or m["model"]
    if model not in BATCH_PRICES:
        raise SystemExit(f"no price on file for {model}; add it to BATCH_PRICES")
    pin, pout = BATCH_PRICES[model]

    n = m["n_prompts"]
    in_tok = n * EST_PROMPT_TOKENS
    out_tok = m["target"] * EST_TOKENS_PER_SENTENCE
    cin, cout = in_tok / 1e6 * pin, out_tok / 1e6 * pout

    print(f"model {model} (batch rates ${pin}/${pout} per 1M)")
    print(f"  requests      : {n:,} in {m['n_chunks']} batch job(s)")
    print(f"  input tokens  : {in_tok/1e6:8.2f}M  -> ${cin:8.2f}")
    print(f"  output tokens : {out_tok/1e6:8.2f}M  -> ${cout:8.2f}")
    print(f"  TOTAL (est.)  : ${cin+cout:8.2f}")
    print(f"  per batch job : ${(cin+cout)/m['n_chunks']:8.2f} "
          f"(~{m['chunk_size']:,} requests each)")
    if any(model.startswith(r) for r in REASONING_MODELS):
        print("\n  !! This is a reasoning model: reasoning tokens bill as OUTPUT.")
        print("     Pin reasoning off or the real output cost can far exceed the above.")
    print("\nNOTE: billing is on ACTUAL tokens, not the max_tokens reservation.")
    print("Estimates assume ~%d tokens/sentence; check real usage after chunk 1."
          % EST_TOKENS_PER_SENTENCE)



# ── client ─────────────────────────────────────────────────────────────────────
def _client():
    from openai import OpenAI
    return OpenAI()


def _load_batch_ids():
    if os.path.exists(BATCH_IDS_FILE):
        with open(BATCH_IDS_FILE) as f:
            return json.load(f)
    return {}


def _save_batch_ids(d):
    with open(BATCH_IDS_FILE, "w") as f:
        json.dump(d, f, indent=2)


def _chunk_files():
    return sorted(glob.glob(BATCH_INPUT_GLOB))


def _submit_chunk(client, chunk_file):
    """Upload one chunk file and create one batch job. Returns batch id."""
    with open(chunk_file, "rb") as fh:
        up = client.files.create(file=fh, purpose="batch")
    batch = client.batches.create(input_file_id=up.id,
                                  endpoint="/v1/chat/completions",
                                  completion_window="24h")
    ids = _load_batch_ids()
    ids[chunk_file] = batch.id
    _save_batch_ids(ids)
    print(f"submitted {chunk_file} -> batch {batch.id} (status={batch.status})")
    return batch.id


def cmd_submit(args):
    client = _client()
    ids = _load_batch_ids()
    if args.infile:
        target = args.infile
    else:
        remaining = [f for f in _chunk_files() if f not in ids]
        if not remaining:
            raise SystemExit("no unsubmitted chunks (run `build` first, or all are submitted)")
        target = remaining[0]
    return _submit_chunk(client, target)


def _errors_of(b):
    return list(b.errors.data) if getattr(b, "errors", None) and b.errors.data else []


BILLING_CODES = ("billing_hard_limit_reached", "insufficient_quota",
                 "insufficient_credits", "quota_exceeded", "account_deactivated")


def _is_billing_error(b):
    for e in _errors_of(b):
        code = (getattr(e, "code", "") or "").lower()
        msg = (getattr(e, "message", "") or "").lower()
        if any(c in code for c in BILLING_CODES):
            return True
        if any(w in msg for w in ("billing", "quota", "credit", "insufficient", "payment")):
            return True
    return False


def _is_token_limit_error(b):
    return any(getattr(e, "code", "") == "token_limit_exceeded" for e in _errors_of(b))


def cmd_status(args):
    client = _client()
    ids = {"<manual>": args.batch_id} if args.batch_id else _load_batch_ids()
    if not ids:
        raise SystemExit("no batch ids; pass --batch-id or run submit/run first")
    done = 0
    for chunk_file, bid in ids.items():
        b = client.batches.retrieve(bid)
        rc = b.request_counts
        errs = _errors_of(b)
        tail = f" | errors={[getattr(e,'code',e) for e in errs]}" if errs else ""
        print(f"{chunk_file}: {bid} status={b.status} "
              f"{rc.completed}/{rc.total} failed={rc.failed}{tail}")
        done += (b.status == "completed")
    total_chunks = len(_chunk_files())
    print(f"\ncompleted {done}/{len(ids)} submitted; {total_chunks} chunk file(s) total")



def _load_fetched():
    if os.path.exists(FETCHED_FILE):
        with open(FETCHED_FILE) as f:
            return set(json.load(f))
    return set()


def _save_fetched(s):
    with open(FETCHED_FILE, "w") as f:
        json.dump(sorted(s), f, indent=2)


def _load_seen(out_path):
    """Rebuild the dedup set from an existing output file so resumes don't dupe."""
    seen = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    seen.add(line)
    return seen


def _append_sentences(out_path, sentences, seen):
    """Append only new sentences, flushing to disk immediately."""
    added = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for c in sentences:
            if c in seen:
                continue
            seen.add(c)
            f.write(c + "\n")
            added += 1
        f.flush()
        os.fsync(f.fileno())
    return added


def _report_failures(client, b, chunk_file):
    """Surface per-request failures inside an otherwise-completed batch."""
    rc = b.request_counts
    if not getattr(rc, "failed", 0):
        return
    print(f"  !! {chunk_file}: {rc.failed:,}/{rc.total:,} requests FAILED inside the batch")
    efid = getattr(b, "error_file_id", None)
    if not efid:
        return
    try:
        txt = client.files.content(efid).text
    except Exception as e:
        print(f"     (could not read error file: {e})")
        return
    codes = {}
    for line in txt.splitlines():
        if not line.strip():
            continue
        try:
            o = json.loads(line)
            err = (o.get("response") or {}).get("body", {}).get("error") or o.get("error") or {}
            code = err.get("code") or err.get("type") or "unknown"
        except Exception:
            code = "unparseable"
        codes[code] = codes.get(code, 0) + 1
    for code, n in sorted(codes.items(), key=lambda kv: -kv[1]):
        print(f"     {n:,} x {code}")
    if any("billing" in c or "quota" in c or "credit" in c for c in codes):
        print("     -> looks like an account-balance problem: top up, then re-run `run`")

# ── fetch + clean ──────────────────────────────────────────────────────────────
def clean_line(line):
    """Keep Hebrew letters, digits and the 12 renderable marks; drop everything else."""
    for a, b in FOLD.items():
        line = line.replace(a, b)
    line = ALLOWED.sub(" ", line)
    line = MULTISPACE.sub(" ", line).strip()
    # the substitutions can leave a space before a closing mark
    line = SPACE_BEFORE_PUNCT.sub(r"\1", line)
    line = SPACE_AFTER_OPEN.sub("(", line)
    return line.strip()


def _fetch_one(client, batch_id):
    """(raw_line_count, cleaned_sentences, batch) for a completed batch, or None."""
    b = client.batches.retrieve(batch_id)
    if b.status != "completed":
        return None
    text = client.files.content(b.output_file_id).text

    raw, kept = 0, []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            content = obj["response"]["body"]["choices"][0]["message"]["content"]
        except Exception:
            continue
        for s in content.splitlines():
            raw += 1
            c = clean_line(s)
            if not c:
                continue
            if not (1 <= len(c.split()) <= MAX_WORDS):
                continue
            kept.append(c)
    return raw, kept, b


def cmd_fetch(args):
    """Fetch every completed batch not already fetched, appending as we go."""
    client = _client()
    ids = {"<manual>": args.batch_id} if getattr(args, "batch_id", None) else _load_batch_ids()
    if not ids:
        raise SystemExit("no batch ids; pass --batch-id or run submit/run first")

    fetched = _load_fetched()
    seen = _load_seen(args.out)
    total_added, pending = 0, 0
    for chunk_file, bid in ids.items():
        if chunk_file in fetched:
            continue
        res = _fetch_one(client, bid)
        if res is None:
            pending += 1
            continue
        raw, kept, b = res
        _report_failures(client, b, chunk_file)
        added = _append_sentences(args.out, kept, seen)
        total_added += added
        fetched.add(chunk_file)
        _save_fetched(fetched)          # persist after EVERY chunk
        print(f"  {chunk_file}: {raw:,} raw -> +{added:,} new unique "
              f"(file now {len(seen):,})")

    print(f"\nadded {total_added:,} new; output holds {len(seen):,} unique sentences"
          + (f"; {pending} chunk(s) still pending" if pending else ""))
    print(f"output: {args.out}")


# ── run: one batch job at a time ───────────────────────────────────────────────
def cmd_run(args):
    chunk_files = _chunk_files()
    if not chunk_files:
        raise SystemExit("no batch_input_*.jsonl found; run `build` first")
    client = _client()

    for chunk_file in chunk_files:
        ids = _load_batch_ids()
        bid = ids.get(chunk_file)

        if bid:
            b = client.batches.retrieve(bid)
            if b.status == "completed":
                print(f"{chunk_file}: already completed ({bid}), skipping")
                continue
            if b.status in ("failed", "expired", "cancelled"):
                print(f"{chunk_file}: previous batch {bid} ended {b.status}, resubmitting")
                bid = None          # <-- actually resubmit
            else:
                print(f"{chunk_file}: batch {bid} is {b.status}, resuming poll")

        attempt = 0
        while True:
            if bid is None:
                bid = _submit_chunk(client, chunk_file)

            # sleep before the first poll: a fresh batch is never done instantly,
            # so this saves a wasted retrieve call per chunk
            while True:
                time.sleep(args.poll)
                b = client.batches.retrieve(bid)
                rc = b.request_counts
                print(f"  [{time.strftime('%H:%M:%S')}] {chunk_file} "
                      f"{b.status} {rc.completed}/{rc.total}", flush=True)
                if b.status in ("completed", "failed", "expired", "cancelled"):
                    break

            if b.status == "completed":
                # save this chunk's output immediately -- if funds or quota run
                # out later, everything up to here is already on disk
                cmd_fetch(args)
                break

            errs = [getattr(e, "code", str(e)) for e in _errors_of(b)]
            print(f"  {chunk_file} ended {b.status}; errors={errs}")

            # token cap is transient: other jobs are draining. wait and retry.
            if _is_token_limit_error(b) and attempt < args.max_retries:
                attempt += 1
                wait = args.retry_wait * attempt
                print(f"  token limit hit; waiting {wait}s then retrying "
                      f"({attempt}/{args.max_retries})")
                time.sleep(wait)
                bid = None
                continue

            if _is_billing_error(b):
                print("\n  This looks like an account-balance / quota problem.")
                print("  Retrying will not help until you top up the account.")
                cmd_fetch(args)      # save everything already completed
                raise SystemExit(
                    f"stopped at {chunk_file} (balance/quota). Results so far are "
                    f"saved in {args.out}. Top up, then re-run `run` -- completed "
                    f"chunks are skipped and output is appended, not overwritten.")

            if args.continue_on_error:
                print(f"  continuing past {chunk_file}")
                break
            cmd_fetch(args)          # save partial work before bailing out
            raise SystemExit(f"stopping at {chunk_file}. Fix, then re-run `run` "
                             f"-- completed chunks are skipped.")

    print("\nall chunks processed; fetching")
    cmd_fetch(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--seed-file", default="seed_words.txt")
    b.add_argument("--model", default=MODEL)
    b.add_argument("--target", type=int, default=TARGET_SENTENCES)
    b.add_argument("--sents-per-prompt", type=int, default=SENTS_PER_PROMPT,
                   help="higher = fewer API requests and cheaper prompts")
    b.add_argument("--words-per-prompt", type=int, default=None,
                   help="default auto-sized to cover the seed bank")
    b.add_argument("--max-tokens", type=int, default=None,
                   help="default derived from --sents-per-prompt")
    b.add_argument("--chunk-size", type=int, default=None,
                   help="requests per batch job; default from --token-limit")
    b.add_argument("--token-limit", type=int, default=ENQUEUED_TOKEN_LIMIT,
                   help="org enqueued-token cap for this model")
    b.set_defaults(func=cmd_build)

    es = sub.add_parser("estimate")
    es.add_argument("--model", default=None)
    es.set_defaults(func=cmd_estimate)

    s = sub.add_parser("submit")
    s.add_argument("--in", dest="infile", default=None)
    s.set_defaults(func=cmd_submit)

    st = sub.add_parser("status")
    st.add_argument("--batch-id", default=None)
    st.set_defaults(func=cmd_status)

    fe = sub.add_parser("fetch")
    fe.add_argument("--batch-id", default=None)
    fe.add_argument("--out", default=OUT_SENTENCES)
    fe.set_defaults(func=cmd_fetch)

    rn = sub.add_parser("run")
    rn.add_argument("--out", default=OUT_SENTENCES)
    rn.add_argument("--poll", type=int, default=300,
                    help="seconds between status polls (default 5 min)")
    rn.add_argument("--max-retries", type=int, default=5,
                    help="retries when a chunk fails on the enqueued-token cap")
    rn.add_argument("--retry-wait", type=int, default=600,
                    help="base seconds to wait before retrying a token-capped chunk")
    rn.add_argument("--continue-on-error", action="store_true")
    rn.set_defaults(func=cmd_run, batch_id=None)   # <-- fixes fetch AttributeError
    args = p.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted -- attempting to save any completed batches...")
        try:
            if args.cmd == "run":
                cmd_fetch(args)
        except Exception as e:
            print(f"  (could not fetch on exit: {e})")
        raise SystemExit(130)
