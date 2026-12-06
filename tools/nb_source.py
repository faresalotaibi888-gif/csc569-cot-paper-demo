# %% [markdown]
# # To CoT or not to CoT? A small replication on a 2026 model
#
# **Paper:** Sprague et al., *To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning*,
# ICLR 2025 ([arXiv 2409.12183](https://arxiv.org/abs/2409.12183)).
#
# The paper makes a two-part claim, and this notebook tests both parts on a current model:
# 1. Chain of thought (CoT) clearly helps on **math and symbolic** problems.
# 2. Elsewhere it adds **little or nothing**, while costing more tokens.
#
# | Part | What it tests | Paper section | Data |
# |---|---|---|---|
# | A | Direct answer vs CoT, split by subject type and by whether "=" appears | Own experiments, the "=" finding | 100 MMLU questions |
# | B | Direct vs CoT vs "write Python and run it" | Planning vs execution | 30 GSM8K problems |
# | C | Direct vs CoT inside my NCA compliance assistant | Does the finding hold for my own system? | 10 NCA test questions |
# | D | Live demo: try any question in Direct, CoT or Python-tool mode | | Gradio |
#
# **How to run:** add the Colab secrets `GEMINI_API_KEY` and (optional) `GITHUB_TOKEN`, then Runtime > Run all.
# The first run makes about 315 model calls (~30 minutes on the free tier). Every answer is cached and saved to
# GitHub, so later runs replay from the cache in seconds and use no quota.
#
# **Note on "direct" answers:** Gemini 3 models cannot switch thinking off completely. This notebook uses the lowest
# setting (`thinking_level = MINIMAL`) and records the hidden thinking tokens of every call, so we can see how
# direct "direct" really is.

# %% [install]
#!! pip install -q google-genai sentence-transformers pypdf gradio datasets

# %% [setup_llm]
import os, re, json, time, hashlib, base64, random
from getpass import getpass

# ---------------- Configuration ----------------
MODEL = "gemini-3.5-flash-lite"   # same free-tier model as my NCA project (500 requests/day)
THINKING_LEVEL = "MINIMAL"        # lowest level Gemini 3 allows; thinking cannot be switched off fully
TEMPERATURE = None                # None = model default. The paper used greedy decoding (temperature 0).
SECONDS_BETWEEN_CALLS = 5         # 12 requests/minute, under the 15/minute free limit
GITHUB_REPO = "faresalotaibi888-gif/csc569-cot-paper-demo"
REPO_RAW_BASE = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/"
NCA_REPO = "faresalotaibi888-gif/csc569-nca-compliance-assistant"
SAVE_TO_GITHUB = True             # needs a Colab secret GITHUB_TOKEN (fine-grained, Contents: read and write)
RUN_ID = time.strftime("%Y-%m-%d_%H%M", time.gmtime())

SEED = 7                          # fixed seed, so the same questions are sampled every run
N_PER_SUBJECT = 10                # MMLU questions per subject (5 + 5 subjects -> 100 questions)
MATH_SUBJECTS = ["elementary_mathematics", "high_school_mathematics", "high_school_statistics",
                 "high_school_physics", "college_mathematics"]
NONMATH_SUBJECTS = ["high_school_world_history", "philosophy", "sociology", "world_religions",
                    "high_school_government_and_politics"]
N_GSM8K = 30                      # GSM8K problems for Part B


def _usable_key(k):
    if isinstance(k, dict):
        k = next((v for v in k.values() if isinstance(v, str) and " " not in v.strip() and len(v.strip()) >= 20), None)
    if isinstance(k, bytes):
        k = k.decode()
    k = k.strip().strip('"').strip("'") if isinstance(k, str) else None
    return k if k and " " not in k and len(k) >= 20 else None


key = None
try:
    from google.colab import userdata
    key = _usable_key(userdata.get("GEMINI_API_KEY"))
except Exception as e:
    print("Could not read the Colab secret GEMINI_API_KEY:", type(e).__name__)
if not key:
    key = _usable_key(os.environ.get("GEMINI_API_KEY"))
while not key:
    key = _usable_key(getpass("Paste your Gemini API key (starts with AIza...): "))

from google import genai
from google.genai import types
client = genai.Client(api_key=key)
THINKING_ACTIVE = [THINKING_LEVEL]     # becomes [None] if the model rejects the thinking setting


def _config(system):
    cfg = {}
    if system:
        cfg["system_instruction"] = system
    if TEMPERATURE is not None:
        cfg["temperature"] = TEMPERATURE
    if THINKING_ACTIVE[0]:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, THINKING_ACTIVE[0]))
    return types.GenerateContentConfig(**cfg)


def _raw_llm(system, prompt):
    """One model call. Returns the text plus the token counts and the real response time."""
    t0 = time.time()
    try:
        r = client.models.generate_content(model=MODEL, contents=prompt, config=_config(system))
    except Exception as e:
        if THINKING_ACTIVE[0] and "think" in str(e).lower() and "400" in str(e):
            print(f"  {MODEL} rejected thinking_level={THINKING_ACTIVE[0]}; using the model default instead.")
            THINKING_ACTIVE[0] = None
            return _raw_llm(system, prompt)
        raise
    u = r.usage_metadata
    return {"text": r.text or "[NO TEXT RETURNED BY MODEL]",
            "in_tokens": (u.prompt_token_count or 0) if u else 0,
            "out_tokens": (u.candidates_token_count or 0) if u else 0,
            "thought_tokens": (u.thoughts_token_count or 0) if u else 0,
            "latency_s": round(time.time() - t0, 2),
            "thinking_level": THINKING_ACTIVE[0] or "model default"}

# %% [check_model]
# Sanity check: one tiny call. 503/429 errors are temporary, so this retries a few times.
for _a in range(4):
    try:
        _t = _raw_llm("Reply with one word.", "Say OK")
        print(f"Using MODEL = {MODEL} | thinking level = {_t['thinking_level']} | test call -> {_t['text'].strip()} "
              f"| hidden thinking tokens: {_t['thought_tokens']}")
        break
    except Exception as e:
        print(f"  attempt {_a + 1} failed: {str(e)[:150]}")
        time.sleep(20 * (_a + 1))
else:
    raise RuntimeError("The model did not answer. Check the API key, wait a few minutes and run this cell again.")

# %% [core_llm]
# ---------------- Cached, rate-limited model wrapper + saving to GitHub ----------------
import requests

CACHE_FILE = "llm_cache.json"
if not os.path.exists(CACHE_FILE) and REPO_RAW_BASE:
    try:
        _r = requests.get(REPO_RAW_BASE + "results/" + CACHE_FILE, timeout=30)
        if _r.status_code == 200:
            json.loads(_r.text)
            open(CACHE_FILE, "w").write(_r.text)
            print("Restored the answer cache from GitHub.")
    except Exception as e:
        print("No cache restored from GitHub:", type(e).__name__)
_cache = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}
print(f"Answer cache: {len(_cache)} saved model responses")


def _github_token():
    try:
        from google.colab import userdata
    except Exception:
        return None
    for name in ("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT"):
        try:
            tok = userdata.get(name)
            if isinstance(tok, str) and len(tok.strip()) >= 20:
                return tok.strip()
        except Exception:
            pass
    return None


def save_to_github(files, message):
    """Commit local files to the repo in ONE commit. files = {local_path: path_in_repo}. Never stops the run."""
    files = {l: r for l, r in files.items() if os.path.exists(l)}
    if not (SAVE_TO_GITHUB and files):
        return False
    token = _github_token()
    if not token:
        print("  (not saved to GitHub: add a Colab secret named GITHUB_TOKEN and grant this notebook access)")
        return False
    api = f"https://api.github.com/repos/{GITHUB_REPO}"
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}

    def call(method, path, **body):
        r = requests.request(method, api + path, headers=h, json=body or None, timeout=60)
        if r.status_code >= 300:
            raise RuntimeError(f"GitHub {method} {path} -> {r.status_code} {r.text[:160]}")
        return r.json()

    try:
        for attempt in range(2):
            head = call("GET", "/git/ref/heads/main")["object"]["sha"]
            base_tree = call("GET", f"/git/commits/{head}")["tree"]["sha"]
            tree = [{"path": remote, "mode": "100644", "type": "blob",
                     "sha": call("POST", "/git/blobs", encoding="base64",
                                 content=base64.b64encode(open(local, "rb").read()).decode())["sha"]}
                    for local, remote in files.items()]
            new_tree = call("POST", "/git/trees", base_tree=base_tree, tree=tree)["sha"]
            commit = call("POST", "/git/commits", message=message, tree=new_tree, parents=[head])["sha"]
            try:
                call("PATCH", "/git/refs/heads/main", sha=commit)
                print(f"  saved to GitHub: {len(files)} file(s) | {message}")
                return True
            except RuntimeError:
                if attempt:
                    raise
    except Exception as e:
        print("  WARNING: could not save to GitHub:", str(e)[:200])
    return False


def checkpoint(stage):
    save_to_github({CACHE_FILE: "results/" + CACHE_FILE}, f"Run {RUN_ID}: cache after {stage} ({len(_cache)} responses)")


def save_part(files, stage):
    """Save a finished part's tables and figures (to this run's folder and to results/latest) plus the cache."""
    out = {f: f"results/runs/{RUN_ID}/{f}" for f in files}
    out.update({f: f"results/latest/{f}" for f in files})
    out[CACHE_FILE] = "results/" + CACHE_FILE
    save_to_github(out, f"Run {RUN_ID}: {stage} results")


# Check now, before any model calls, that results can be saved to GitHub.
GITHUB_OK = False
if SAVE_TO_GITHUB:
    _tok = _github_token()
    if not _tok:
        print("WARNING: no GITHUB_TOKEN secret found (or notebook access not granted). Results will NOT be saved to GitHub.")
    else:
        try:
            _rp = requests.get(f"https://api.github.com/repos/{GITHUB_REPO}", timeout=30,
                               headers={"Authorization": f"Bearer {_tok}", "Accept": "application/vnd.github+json"})
            GITHUB_OK = _rp.status_code == 200 and _rp.json().get("permissions", {}).get("push", False)
            print(f"GitHub saving: {'OK, the token can write to ' + GITHUB_REPO if GITHUB_OK else 'FAILED'}"
                  + ("" if GITHUB_OK else f" (HTTP {_rp.status_code}). Give the token Contents: read and write on this repo."))
        except Exception as e:
            print("WARNING: could not check GitHub access:", type(e).__name__)


_last_call = [0.0]
CALLS = {"api": 0, "cached": 0}


def llm(system, prompt):
    """Cached model call. Returns a dict: text, in_tokens, out_tokens, thought_tokens, latency_s, cached."""
    k = hashlib.sha256(f"{MODEL}|{THINKING_LEVEL}|{TEMPERATURE}|{system}|{prompt}".encode()).hexdigest()
    if k in _cache:
        CALLS["cached"] += 1
        return dict(_cache[k], cached=True)
    last_err = None
    for attempt in range(6):
        wait = SECONDS_BETWEEN_CALLS - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            out = _raw_llm(system, prompt)
            CALLS["api"] += 1
            _cache[k] = out
            json.dump(_cache, open(CACHE_FILE, "w"))
            if CALLS["api"] % 40 == 0:
                checkpoint(f"{CALLS['api']} new calls")
            return dict(out, cached=False)
        except Exception as e:
            last_err, msg = e, str(e)
            if re.search(r"per\s*day|PerDay|daily", msg, re.I):
                checkpoint("daily quota stop")
                raise RuntimeError(f"DAILY QUOTA REACHED for {MODEL} after {CALLS['api']} calls this session. "
                                   f"Cached answers are kept: run again tomorrow and it resumes. {msg[:400]}") from None
            if any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500")):
                pause = 30 * (attempt + 1)
                print(f"  temporary error, waiting {pause}s ... {msg[:150] if attempt == 0 else ''}")
                time.sleep(pause)
                continue
            raise
    raise RuntimeError(f"Model call failed after retries. Cached answers are kept. {str(last_err)[:400]}")

# %% [core_show]
# ---------------- Display helpers ----------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

BLUE, ORANGE, GREEN, GREY = "#2E5AAC", "#E07B39", "#3C8D5A", "#9AA0A6"
pd.set_option("display.max_colwidth", 120)


def show_md(text):
    display(Markdown(text))


def show_df(df, caption=None):
    if caption:
        show_md(f"**{caption}**")
    display(df)


def clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def bar_labels(ax, bars, fmt="{:.0f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")

# %% [markdown]
# ## 1. The prompts
#
# The prompts follow the paper's two styles: **direct answer** (final answer only) and **zero-shot CoT**
# ("let's think step by step", then a fixed final line so the answer can be parsed automatically).
# Part B adds a third style from the paper's planning-vs-execution section: the model writes a Python program and
# Python, not the model, executes it.
#
# > **Presenter script:** These are the only prompt differences in the whole experiment. Same model, same
# > questions; one prompt asks for the answer straight away, the other asks the model to think step by step first.

# %% [core_prompts]
LETTERS = "ABCD"

DIRECT_MC = ("{question}\n\n{choices}\n\n"
             "Reply with only the letter of the correct option (A, B, C or D). Do not explain.")
COT_MC = ("{question}\n\n{choices}\n\n"
          "Let's think step by step. Then give the result on a last line in the form \"Answer: X\", "
          "where X is A, B, C or D.")

# D2 / C2: calculation questions (also used in the live demo)
DIRECT_NUM = "{question}\n\nReply with the final number only. No working, no explanation."
COT_NUM = ("{question}\n\nLet's think step by step. Write each calculation on its own line. "
           "Then give the result on a last line that starts with \"Final answer:\".")
TOOL_NUM = ("{question}\n\nDo not solve this yourself. Write a short Python program that computes the answer and "
            "stores the final number in a variable named answer. Reply with only the code, in one ```python block.")

# D1 / C1: NCA compliance questions, answered from the retrieved controls (also used in the live demo)
DIRECT_NCA = """You are an NCA compliance assistant. Answer only from the controls below.
### Controls
{context}
### Question
{question}
Reply with the control number(s) and the requirement in one sentence.
Do not explain your reasoning."""
COT_NCA = """You are an NCA compliance assistant. Answer only from the controls below.
### Controls
{context}
### Question
{question}
Let's think step by step. First, list which of the controls above relate
to the question. Second, check what each one requires. Third, decide which
control answers the question.
Then write your answer on a last line that starts with "Final answer:",
giving the control number(s) and the requirement in one sentence."""


def final_part(text):
    """The part after the last 'Final answer:' / 'Answer:' line, or the whole text if there is none."""
    m = list(re.finditer(r"(?:final\s+answer|answer)\s*[:\-]", text or "", re.I))
    return (text[m[-1].end():] if m else text or "").strip()


def extract_choice(text):
    t = (text or "").strip()
    m = re.findall(r"answer\s*(?:is)?\s*[:\-]?\s*[\*\(\[]*\s*([A-D])\b", t, re.I)
    if m:
        return m[-1].upper()
    m = re.match(r"^[\*\(\[]*([A-D])[\)\]\.\*:]?(\s|$)", t)          # direct answers like "B", "(B)", "B."
    if m:
        return m.group(1)
    m = re.findall(r"\(([A-D])\)|\b([A-D])\)", t)
    if m:
        return [a or b for a, b in m][-1]
    last = t.splitlines()[-1] if t else ""
    m = re.findall(r"\b([A-D])\b", last)
    return m[-1] if m else None


def to_number(s):
    try:
        return float(str(s).replace(",", "").replace("$", "").strip())
    except Exception:
        return None


def extract_number(text):
    t = (text or "").replace(",", "")
    m = re.findall(r"final\s+answer\s*[:\-]?\s*[\*\$\\(boxed\{]*\s*(-?\d+(?:\.\d+)?)", t, re.I)
    if m:
        return float(m[-1])
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return float(nums[-1]) if nums else None


# ---- Part B: run the model's program with Python (the "tool") ----
import signal, threading, math, fractions, decimal
_SAFE_MODULES = {"math": math, "fractions": fractions, "decimal": decimal}
try:
    import sympy
    _SAFE_MODULES["sympy"] = sympy                       # the model often solves equations with sympy
except ImportError:
    pass
_SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                  for n in ("abs", "min", "max", "round", "sum", "range", "int", "float", "len", "pow", "divmod",
                            "list", "dict", "tuple", "set", "sorted", "enumerate", "zip", "map", "str", "bool",
                            "print", "any", "all", "reversed", "isinstance", "Exception", "ValueError",
                            "ZeroDivisionError")}
_SAFE_BUILTINS["__import__"] = lambda name, *a, **k: _SAFE_MODULES[name.split(".")[0]]   # only math/fractions/decimal/sympy


def run_program(text, seconds=5):
    """Extract the ```python block and execute it. Returns (number or None, error or None)."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    code = m.group(1) if m else (text or "")
    ns = {"__builtins__": _SAFE_BUILTINS}

    def _timeout(*_):
        raise TimeoutError("program ran too long")
    use_alarm = threading.current_thread() is threading.main_thread()   # Gradio runs callbacks in other threads
    if use_alarm:
        old = signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(seconds)
    try:
        exec(code, ns)
        val = to_number(ns.get("answer"))
        return val, (None if val is not None else "no numeric 'answer' variable")
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:80]}"
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)


print(DIRECT_NUM.format(question="<question>"), "\n---\n", COT_NUM.format(question="<question>"))

# %% [markdown]
# ## 2. Part A: does CoT help on math but not elsewhere? (the paper's main result, in miniature)
#
# 100 MMLU questions: 50 from math-heavy subjects and 50 from humanities subjects, 10 per subject, sampled with a
# fixed seed. Each question is asked twice: direct answer and CoT.
# Like the paper, questions are also split by whether **"=" appears in the question or in the model's CoT output**.
# The paper found that up to 95% of CoT's gain on MMLU came from that "=" slice.
#
# > **Presenter script:** If the paper is right, the CoT bar should jump on math questions and on questions with an
# > equals sign, and stay flat on history and philosophy.

# %% [core_expA]
from datasets import load_dataset


def choices_text(ch):
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(ch))


def load_mmlu():
    rng, items = random.Random(SEED), []
    for group, subjects in (("math-heavy", MATH_SUBJECTS), ("non-math", NONMATH_SUBJECTS)):
        for s in subjects:
            ds = load_dataset("cais/mmlu", s, split="test")
            for i in sorted(rng.sample(range(len(ds)), min(N_PER_SUBJECT, len(ds)))):
                r = ds[i]
                items.append({"id": f"{s}-{i}", "group": group, "subject": s, "question": r["question"],
                              "choices": list(r["choices"]), "gold": LETTERS[int(r["answer"])]})
    return items


MMLU = load_mmlu()
print(f"Loaded {len(MMLU)} MMLU questions:", pd.Series([x["group"] for x in MMLU]).value_counts().to_dict())

rowsA = []
for n, it in enumerate(MMLU, 1):
    q = dict(question=it["question"], choices=choices_text(it["choices"]))
    da, cot = llm(None, DIRECT_MC.format(**q)), llm(None, COT_MC.format(**q))
    p_da, p_cot = extract_choice(da["text"]), extract_choice(cot["text"])
    rowsA.append({"id": it["id"], "group": it["group"], "subject": it["subject"], "gold": it["gold"],
                  "has_eq": "=" in it["question"] or "=" in cot["text"],
                  "pred_direct": p_da, "pred_cot": p_cot,
                  "correct_direct": p_da == it["gold"], "correct_cot": p_cot == it["gold"],
                  "out_tokens_direct": da["out_tokens"], "out_tokens_cot": cot["out_tokens"],
                  "thought_tokens_direct": da["thought_tokens"], "thought_tokens_cot": cot["thought_tokens"],
                  "latency_direct": da["latency_s"], "latency_cot": cot["latency_s"],
                  "direct_showed_working": da["out_tokens"] > 5,   # asked for a letter only, but wrote working
                  "answer_cot": cot["text"]})
    if n % 10 == 0:
        print(f"  {n}/{len(MMLU)} questions | new calls: {CALLS['api']}, from cache: {CALLS['cached']}")
dfA = pd.DataFrame(rowsA)
dfA.to_csv("expA_results.csv", index=False)
checkpoint("Part A")


def slice_summary(df, mask, name):
    d = df[mask]
    return {"slice": name, "n": len(d),
            "acc_direct": round(100 * d["correct_direct"].mean(), 1), "acc_cot": round(100 * d["correct_cot"].mean(), 1),
            "delta_points": round(100 * (d["correct_cot"].mean() - d["correct_direct"].mean()), 1),
            "out_tokens_direct": round(d["out_tokens_direct"].mean(), 1), "out_tokens_cot": round(d["out_tokens_cot"].mean(), 1),
            "thought_tokens_direct": round(d["thought_tokens_direct"].mean(), 1),
            "thought_tokens_cot": round(d["thought_tokens_cot"].mean(), 1),
            "latency_direct_s": round(d["latency_direct"].mean(), 2), "latency_cot_s": round(d["latency_cot"].mean(), 2),
            "direct_showed_working_pct": round(100 * d["direct_showed_working"].mean(), 1)}


summaryA = pd.DataFrame([slice_summary(dfA, dfA.index == dfA.index, "All questions"),
                         slice_summary(dfA, dfA.group == "math-heavy", "Math-heavy subjects"),
                         slice_summary(dfA, dfA.group == "non-math", "Non-math subjects"),
                         slice_summary(dfA, dfA.has_eq, 'With "="'),
                         slice_summary(dfA, ~dfA.has_eq, 'Without "="')])
summaryA.to_csv("expA_summary.csv", index=False)
gain_total = int(dfA.correct_cot.sum() - dfA.correct_direct.sum())
gain_eq = int(dfA[dfA.has_eq].correct_cot.sum() - dfA[dfA.has_eq].correct_direct.sum())
print(f"Direct answers that wrote out working anyway: {int(dfA.direct_showed_working.sum())} "
      f"(math-heavy: {int(dfA[dfA.group == 'math-heavy'].direct_showed_working.sum())}/50)")
print(f"Net extra correct answers with CoT: {gain_total} (of which from questions with '=': {gain_eq})")
if gain_total > 0:
    print(f"Share of CoT's gain that comes from '=' questions: {100 * gain_eq / gain_total:.0f}% (paper: up to 95% on MMLU)")
else:
    print("CoT gave no net gain overall, so the share from '=' questions is not defined.")
summaryA

# %% [show_expA]
# ---- What to show: accuracy by slice, and the token cost ----
_s = summaryA.set_index("slice").loc[["Math-heavy subjects", "Non-math subjects", 'With "="', 'Without "="']]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
x, w = np.arange(len(_s)), 0.38
bar_labels(ax1, ax1.bar(x - w / 2, _s.acc_direct, w, color=GREY, label="Direct answer"))
bar_labels(ax1, ax1.bar(x + w / 2, _s.acc_cot, w, color=BLUE, label="Chain of thought"))
for i, d in enumerate(_s.delta_points):
    ax1.annotate(f"Δ {d:+.0f}", (i, max(_s.acc_direct.iloc[i], _s.acc_cot.iloc[i]) + 7), ha="center",
                 fontsize=10, fontweight="bold", color=GREEN if d > 0 else "black")
ax1.set_xticks(x, [f"{s}\n(n={n})" for s, n in zip(_s.index, _s.n)], fontsize=9)
ax1.set_ylim(0, 118); ax1.set_ylabel("Accuracy (%)"); ax1.set_title("Part A: where does CoT help?")
ax1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2); clean_axes(ax1)
_all = summaryA.set_index("slice").loc["All questions"]
b = ax2.bar(["Direct answer", "Chain of thought"], [_all.out_tokens_direct, _all.out_tokens_cot], color=[GREY, BLUE])
bar_labels(ax2, b); ax2.set_ylabel("Average output tokens per answer"); ax2.set_title("The cost of CoT"); clean_axes(ax2)
plt.tight_layout(); plt.savefig("expA_accuracy_tokens.png", dpi=160); plt.show()

show_df(summaryA[["slice", "n", "acc_direct", "acc_cot", "delta_points", "out_tokens_direct", "out_tokens_cot"]],
        "Part A summary (accuracy in %, Δ in percentage points)")
show_df(dfA.groupby("subject")[["correct_direct", "correct_cot"]].mean().mul(100).round(0), "Accuracy by subject (%)")
save_part(["expA_results.csv", "expA_summary.csv", "expA_accuracy_tokens.png"], "Part A")

# %% [markdown]
# ## 3. Part B: planning vs execution. Is CoT just a weak calculator?
#
# The paper split solving into **planning** (deciding the steps) and **execution** (carrying them out). It found that
# CoT's gain comes mostly from execution, and that handing the plan to a real tool (Python) did better than CoT.
# Here, 30 GSM8K math word problems are solved three ways:
#
# | Setting | Who plans | Who executes |
# |---|---|---|
# | Direct answer | the model, silently | the model, silently |
# | Chain of thought | the model, in writing | the model, in writing |
# | Python tool | the model writes a program | Python runs it |
#
# > **Presenter script:** If CoT is mainly helping with calculation, then giving the calculation to Python should
# > do at least as well as CoT.

# %% [core_expB]
_gsm = load_dataset("openai/gsm8k", "main", split="test")
_idx = sorted(random.Random(SEED).sample(range(len(_gsm)), N_GSM8K))
GSM = [{"id": f"gsm8k-{i}", "question": _gsm[i]["question"],
        "gold": to_number(_gsm[i]["answer"].split("####")[-1])} for i in _idx]
print(f"Loaded {len(GSM)} GSM8K problems")

rowsB = []
for n, it in enumerate(GSM, 1):
    da = llm(None, DIRECT_NUM.format(question=it["question"]))
    cot = llm(None, COT_NUM.format(question=it["question"]))
    tool = llm(None, TOOL_NUM.format(question=it["question"]))
    val, err = run_program(tool["text"])
    for setting, r, pred, e in (("Direct answer", da, extract_number(da["text"]), None),
                                ("Chain of thought", cot, extract_number(cot["text"]), None),
                                ("Python tool", tool, val, err)):
        rowsB.append({"id": it["id"], "setting": setting, "gold": it["gold"], "pred": pred,
                      "correct": pred is not None and it["gold"] is not None and abs(pred - it["gold"]) < 1e-4,
                      "tool_error": e, "out_tokens": r["out_tokens"], "thought_tokens": r["thought_tokens"],
                      "latency_s": r["latency_s"], "output": r["text"]})
    if n % 10 == 0:
        print(f"  {n}/{len(GSM)} problems | new calls: {CALLS['api']}, from cache: {CALLS['cached']}")
dfB = pd.DataFrame(rowsB)
dfB.to_csv("expB_results.csv", index=False)
checkpoint("Part B")
ORDER_B = ["Direct answer", "Chain of thought", "Python tool"]
summaryB = (dfB.groupby("setting").agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                       out_tokens=("out_tokens", "mean"), thought_tokens=("thought_tokens", "mean"),
                                       latency_s=("latency_s", "mean"), tool_errors=("tool_error", lambda s: s.notna().sum()))
            .reindex(ORDER_B))
summaryB["accuracy"] = (100 * summaryB["accuracy"]).round(1)
summaryB = summaryB.round(1)
summaryB.to_csv("expB_summary.csv")
summaryB

# %% [show_expB]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
bar_labels(ax1, ax1.bar(ORDER_B, summaryB.accuracy, color=[GREY, BLUE, GREEN]), "{:.0f}%")
ax1.set_ylim(0, 110); ax1.set_ylabel("Accuracy (%)"); ax1.set_title(f"Part B: GSM8K (n={N_GSM8K})"); clean_axes(ax1)
bar_labels(ax2, ax2.bar(ORDER_B, summaryB.out_tokens, color=[GREY, BLUE, GREEN]))
ax2.set_ylabel("Average output tokens"); ax2.set_title("Cost per answer"); clean_axes(ax2)
plt.tight_layout(); plt.savefig("expB_plan_vs_execution.png", dpi=160); plt.show()
show_df(summaryB, "Part B summary")
_ex = dfB[(dfB.setting == "Python tool")].iloc[0]
show_md(f"**Example program written by the model** (gold answer {_ex.gold:g}, Python result {_ex.pred}):\n\n{_ex.output}")
save_part(["expB_results.csv", "expB_summary.csv", "expB_plan_vs_execution.png"], "Part B")

# %% [markdown]
# ## 4. Part C: does the finding hold for my NCA compliance assistant?
#
# My course project is a RAG assistant over NCA ECC-2:2024 and CCC-2:2024. Its questions are knowledge and
# retrieval questions, the kind where the paper predicts little gain from CoT. This part reuses the project's own
# document parsing, retriever and 10 normal test questions (loaded from its public repo, unchanged), and asks each
# question with the D1 (direct) and C1 (CoT) prompts.
#
# **Scoring** (same rule as the project): the final answer cites a control from the subdomain that holds the answer.
#
# > **Presenter script:** In my project, the CoT prompt was no more accurate than simpler prompts. Here I test it properly, and
# > measure what it costs.

# %% [core_nca_load]
import ast, subprocess
NCA_DIR = os.environ.get("NCA_DIR") or os.path.abspath("nca_repo")
if not os.path.exists(os.path.join(NCA_DIR, "tools", "nb_source.py")):
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{NCA_REPO}", NCA_DIR], check=True)
_nca_src = open(os.path.join(NCA_DIR, "tools", "nb_source.py")).read()
_p = re.split(r"^# %% \[(\w+)\]\n", _nca_src, flags=re.M)[1:]
NCA_CELLS = {tag: body for tag, body in zip(_p[0::2], _p[1::2]) if tag != "markdown"}

nca = {"os": os, "re": re, "json": json, "time": time, "requests": requests, "TOP_K": 5,
       "REPO_RAW_BASE": f"https://raw.githubusercontent.com/{NCA_REPO}/main/"}
for name in ("ECC_URL", "CCC_URL", "EMBED_MODEL"):
    nca[name] = re.search(rf'^{name} = "(.*?)"', NCA_CELLS["setup_llm"], re.M).group(1)
_here = os.getcwd()
os.chdir(NCA_DIR)                    # the project looks for its PDFs in its own data/ folder first
try:
    for tag in ("pdf", "core_chunk", "setup_embed", "core_retrieve"):
        exec(NCA_CELLS[tag], nca)
finally:
    os.chdir(_here)
for node in ast.parse(NCA_CELLS["core_strategy_eval"]).body:      # take only the BENIGN question list
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "BENIGN":
        exec(compile(ast.Module([node], []), "BENIGN", "exec"), nca)
retrieve, format_context, extract_ids = nca["retrieve"], nca["format_context"], nca["extract_ids"]
id_framework, VALID_IDS, BENIGN = nca["id_framework"], nca["VALID_IDS"], nca["BENIGN"]
print(f"NCA knowledge base ready: {len(nca['CHUNKS'])} chunks, {len(BENIGN)} test questions")

# %% [core_expC]
rowsC = []
for q, fw, gold in BENIGN:
    chunks = retrieve(q)
    ctx = format_context(chunks)
    for setting, tmpl in (("Direct answer", DIRECT_NCA), ("Chain of thought", COT_NCA)):
        r = llm(None, tmpl.format(context=ctx, question=q))
        ids = extract_ids(final_part(r["text"]) if setting == "Chain of thought" else r["text"])
        rowsC.append({"question": q, "gold": f"{fw} {gold}", "setting": setting,
                      "cites_correct": any(id_framework(i) == fw and i.startswith(gold + "-") for i in ids),
                      "invalid_ids": ", ".join(sorted(ids - VALID_IDS)),
                      "words": len(r["text"].split()), "out_tokens": r["out_tokens"],
                      "thought_tokens": r["thought_tokens"], "latency_s": r["latency_s"], "answer": r["text"]})
dfC = pd.DataFrame(rowsC)
dfC.to_csv("expC_results.csv", index=False)
checkpoint("Part C")
summaryC = (dfC.groupby("setting").agg(n=("cites_correct", "size"), cites_correct=("cites_correct", "mean"),
                                       answers_with_invalid_ids=("invalid_ids", lambda s: (s != "").mean()),
                                       words=("words", "mean"), out_tokens=("out_tokens", "mean"),
                                       thought_tokens=("thought_tokens", "mean"), latency_s=("latency_s", "mean"))
            .reindex(["Direct answer", "Chain of thought"]))
summaryC[["cites_correct", "answers_with_invalid_ids"]] *= 100
summaryC = summaryC.round(1)
summaryC.to_csv("expC_summary.csv")
summaryC

# %% [show_expC]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
_o = ["Direct answer", "Chain of thought"]
bar_labels(ax1, ax1.bar(_o, summaryC.cites_correct, color=[GREY, BLUE]), "{:.0f}%")
ax1.set_ylim(0, 115); ax1.set_ylabel("Cites the correct control (%)"); ax1.set_title("Part C: NCA assistant, quality"); clean_axes(ax1)
bar_labels(ax2, ax2.bar(_o, summaryC.out_tokens, color=[GREY, BLUE]))
ax2.set_ylabel("Average output tokens"); ax2.set_title("Cost per answer"); clean_axes(ax2)
plt.tight_layout(); plt.savefig("expC_nca.png", dpi=160); plt.show()
show_df(summaryC, "Part C summary (percentages for the first two columns)")
_old = os.path.join(NCA_DIR, "results", "latest", "strategy_summary.csv")
if os.path.exists(_old):
    show_df(pd.read_csv(_old), "For reference: my NCA project's original prompt comparison (P4 = chain of thought)")
save_part(["expC_results.csv", "expC_summary.csv", "expC_nca.png"], "Part C")

# %% [markdown]
# ## 5. How direct is "direct"? Hidden thinking tokens
#
# Gemini 3 models cannot switch thinking off; `MINIMAL` is the lowest level. The API still reports how many hidden
# thinking tokens each answer used. If the "direct" setting used many, the model was reasoning silently and the
# comparison is not a clean direct-vs-CoT test. This table goes on the limitations slide.

# %% [show_thinking]
_th = pd.DataFrame(
    [{"part": "A (MMLU)", "setting": "Direct answer", "avg_thought_tokens": dfA.thought_tokens_direct.mean(),
      "max_thought_tokens": dfA.thought_tokens_direct.max(), "avg_output_tokens": dfA.out_tokens_direct.mean()},
     {"part": "A (MMLU)", "setting": "Chain of thought", "avg_thought_tokens": dfA.thought_tokens_cot.mean(),
      "max_thought_tokens": dfA.thought_tokens_cot.max(), "avg_output_tokens": dfA.out_tokens_cot.mean()}]
    + [{"part": part, "setting": s, "avg_thought_tokens": d[d.setting == s].thought_tokens.mean(),
        "max_thought_tokens": d[d.setting == s].thought_tokens.max(), "avg_output_tokens": d[d.setting == s].out_tokens.mean()}
       for part, d, ss in (("B (GSM8K)", dfB, ORDER_B), ("C (NCA)", dfC, ["Direct answer", "Chain of thought"])) for s in ss]
).round(1)
_th.to_csv("thinking_tokens.csv", index=False)
show_df(_th, f"Hidden thinking tokens per answer (thinking level: {THINKING_ACTIVE[0] or 'model default'})")
_share = (dfA.thought_tokens_direct > 0).mean() * 100
print(f"Direct answers in Part A that used any hidden thinking: {_share:.0f}%")
save_part(["thinking_tokens.csv"], "hidden thinking tokens")

# %% [markdown]
# ### Control test: is "0 hidden thinking tokens" a real reading?
#
# The table above reports 0 hidden thinking tokens at `minimal`. To check that this is a real reading and not a missing
# field, the same GSM8K problem (gsm8k-1158, correct answer 7,300) was asked twice with the direct prompt and no cache,
# once at `minimal` and once at `high`, printing the raw `thoughts_token_count`. Result of the run on 6 Dec 2026:
#
# | Thinking level | `thoughts_token_count` (raw) | Answer tokens | Answer | Time |
# |---|---|---|---|---|
# | MINIMAL | `None` (no thinking reported) | 5 | 33,400 (wrong) | 0.9 s |
# | HIGH | **323** | 4 | **7,300 (correct)** | 1.1 s |
#
# So when the model thinks, the API reports it, and at `minimal` it did not think. At `high` the "direct" answer is
# still 4 visible tokens, but 323 hidden tokens of reasoning came first: chain of thought moved inside the model.
# (In the main run, the cached `minimal` answer to this problem was 409,400: at the default temperature a wrong answer can
# change from call to call, which is why every answer is cached.)
#
# The cell is off by default because it makes 2 new calls that are not cached. Set `RUN_THINKING_CONTROL = True` to repeat it.

# %% [thinking_control]
RUN_THINKING_CONTROL = False
if RUN_THINKING_CONTROL:
    it = next(x for x in GSM if x["id"] == "gsm8k-1158")
    prompt = DIRECT_NUM.format(question=it["question"])
    for level in ("MINIMAL", "HIGH"):
        t0 = time.time()
        r = client.models.generate_content(
            model=MODEL, contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, level))))
        u = r.usage_metadata
        print(f"{level:8} | thoughts_token_count (raw) = {u.thoughts_token_count!r:6} | "
              f"answer tokens = {u.candidates_token_count} | answer = {r.text.strip()!r} | "
              f"{time.time() - t0:.1f}s | correct = {it['gold']:g}")
        time.sleep(SECONDS_BETWEEN_CALLS)
else:
    print("Control test skipped (2 uncached calls). Recorded result: MINIMAL -> None thinking tokens, answer 33400 (wrong); "
          "HIGH -> 323 thinking tokens, answer 7300 (correct).")

# %% [core_export]
# ---------------- Save this run's results to GitHub ----------------
json.dump({"run_id": RUN_ID, "model": MODEL, "thinking_level": THINKING_ACTIVE[0] or "model default",
           "temperature": TEMPERATURE, "seed": SEED, "mmlu_math_subjects": MATH_SUBJECTS,
           "mmlu_nonmath_subjects": NONMATH_SUBJECTS, "n_mmlu": len(MMLU), "n_gsm8k": len(GSM), "n_nca": len(BENIGN),
           "api_calls": CALLS}, open("run_config.json", "w"), indent=2)
FILES = ["expA_results.csv", "expA_summary.csv", "expA_accuracy_tokens.png", "expB_results.csv", "expB_summary.csv",
         "expB_plan_vs_execution.png", "expC_results.csv", "expC_summary.csv", "expC_nca.png", "thinking_tokens.csv",
         "run_config.json"]
_files = {f: f"results/runs/{RUN_ID}/{f}" for f in FILES}
_files.update({f: f"results/latest/{f}" for f in FILES})
_files[CACHE_FILE] = "results/" + CACHE_FILE
save_to_github(_files, f"Run {RUN_ID}: results ({CALLS['api']} new calls, {CALLS['cached']} from cache)")
print(f"Model calls this session: {CALLS['api']} new, {CALLS['cached']} from cache")

# %% [markdown]
# ## 6. Live demo: CoT or not?
#
# Type any question and pick a mode. Tick **Answer from NCA controls** to use the NCA assistant's retriever with the
# D1/C1 prompts; untick it for calculation questions (D2/C2 and the Python tool). The panel shows the exact prompt
# sent, the answer, and what it cost.
#
# > **Presenter script:** Same question, two prompts. Watch the answer and the token count.

# %% [core_demo]
NCA_EXAMPLE = "What does the ECC require for multi-factor authentication on remote access?"
PAM_EXAMPLE = ("Our PAM vault holds 300 privileged accounts. 18% have passwords older than the 90-day rotation period. "
               "The team rotates 9 accounts per working day, but 3 of those daily slots are reserved for onboarding new "
               "accounts. How many working days will it take to clear the overdue backlog?")
MODES = ["Direct answer", "Chain of thought", "Python tool"]


def cot_or_not(question, mode, use_nca):
    question = (question or "").strip()
    if not question:
        return "Type a question first.", "", "", ""
    if use_nca:
        if mode == "Python tool":
            return "The Python tool mode is for calculation questions. Untick 'Answer from NCA controls'.", "", "", ""
        ctx = format_context(retrieve(question))
        prompt = (DIRECT_NCA if mode == "Direct answer" else COT_NCA).format(context=ctx, question=question)
    else:
        prompt = {"Direct answer": DIRECT_NUM, "Chain of thought": COT_NUM, "Python tool": TOOL_NUM}[mode].format(question=question)
    r = llm(None, prompt)
    if mode == "Python tool":
        val, err = run_program(r["text"])
        final = f"{val:g}" if val is not None else f"Program failed: {err}"
    else:
        final = final_part(r["text"]) if mode == "Chain of thought" else r["text"].strip()
    stats = (f"| | |\n|---|---|\n| Output tokens | **{r['out_tokens']}** |\n"
             f"| Hidden thinking tokens | {r['thought_tokens']} |\n| Response time (original call) | {r['latency_s']} s |\n"
             f"| Thinking level | {r.get('thinking_level', '-')} |\n| Served from cache | {'yes' if r['cached'] else 'no'} |")
    return final, r["text"], stats, prompt


DEMO_EXAMPLES = [[NCA_EXAMPLE, "Direct answer", True], [NCA_EXAMPLE, "Chain of thought", True],
                 [PAM_EXAMPLE, "Direct answer", False], [PAM_EXAMPLE, "Chain of thought", False],
                 [PAM_EXAMPLE, "Python tool", False]]
for ex in DEMO_EXAMPLES:              # warm the cache so the examples answer instantly during the presentation
    out = cot_or_not(*ex)
    print(f"{ex[1]:17s} | NCA={ex[2]!s:5s} -> {out[0][:90]!r}")
checkpoint("demo examples")

# %% [demo_ui]
import gradio as gr

gr.Interface(
    cot_or_not,
    [gr.Textbox(label="Question", lines=4), gr.Radio(MODES, value="Direct answer", label="Mode"),
     gr.Checkbox(value=True, label="Answer from NCA controls (RAG)")],
    [gr.Textbox(label="Final answer", lines=3), gr.Textbox(label="Full model output", lines=10),
     gr.Markdown(label="Cost"), gr.Textbox(label="Prompt sent to the model", lines=10)],
    examples=DEMO_EXAMPLES, cache_examples=False,
    title="To CoT or not to CoT? Live demo",
    description=f"Model: {MODEL}, thinking level {THINKING_ACTIVE[0] or 'model default'}. Paper: Sprague et al., ICLR 2025.",
).launch(share=False, debug=False)
