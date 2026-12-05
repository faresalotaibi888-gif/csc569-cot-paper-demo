"""Run the notebook's cells offline: stub Gemini client, stub datasets, stub embedder, the real NCA repo code.
Usage: python tools/test_nb.py <path to a local clone of the NCA project repo>"""
import os, re, sys, types as pytypes, tempfile, threading, hashlib
import numpy as np
import matplotlib; matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
NCA_CLONE = os.path.abspath(sys.argv[1])
src = open(os.path.join(HERE, "nb_source.py")).read()
parts = re.split(r"^# %% \[(\w+)\]\n", src, flags=re.M)[1:]
cells = [(t, b) for t, b in zip(parts[0::2], parts[1::2]) if t not in ("markdown", "install")]

# ---- stub datasets ----
def load_dataset(name, cfg=None, split=None):
    if name == "cais/mmlu":
        math_like = "math" in cfg or "statistics" in cfg or "physics" in cfg
        return [{"question": (f"If x + {i} = {2 * i}, what is x?" if math_like else f"Which thinker {i} wrote this?"),
                 "choices": [str(i), str(i + 1), str(i + 2), str(i + 3)], "answer": i % 4} for i in range(20)]
    return [{"question": f"Sam has {i} apples and buys {i + 2} more. How many?", "answer": f"steps\n#### {2 * i + 2}"}
            for i in range(40)]
sys.modules["datasets"] = pytypes.SimpleNamespace(load_dataset=load_dataset)

# ---- stub embedder (deterministic pseudo-random unit vectors) ----
class SentenceTransformer:
    def __init__(self, name): pass
    def encode(self, texts, **k):
        out = []
        for t in texts:
            v = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=384)
            out.append(v / np.linalg.norm(v))
        return np.array(out)
sys.modules["sentence_transformers"] = pytypes.SimpleNamespace(SentenceTransformer=SentenceTransformer)

# ---- requests: no network; any PDF request gets the CCC file (exercises the project's fallback chunking) ----
import requests
CCC_BYTES = open(os.path.join(NCA_CLONE, "data", "CCC-2-2024-EN.pdf"), "rb").read()
class _Resp:
    status_code, content, text = 200, CCC_BYTES, ""
    def raise_for_status(self): pass
def _get(url, *a, **k):
    if url.endswith(".pdf") or url.endswith("-.pdf"):
        return _Resp()
    raise requests.ConnectionError("offline test")
requests.get = _get

# ---- stub Gemini client ----
SEEN_CONFIG = []
class _Usage:
    def __init__(self, out, th): self.prompt_token_count, self.candidates_token_count, self.thoughts_token_count = 50, out, th
class _R:
    def __init__(self, text, th=0): self.text, self.usage_metadata = text, _Usage(len(text.split()) + 1, th)
class _Models:
    def generate_content(self, model, contents, config):
        SEEN_CONFIG.append(config)
        p = contents
        n = int(hashlib.md5(p.encode()).hexdigest()[:4], 16)
        if "Say OK" in p: return _R("OK")
        if "letter of the correct option" in p: return _R("ABCD"[n % 4] + ".", th=n % 3)
        if 'in the form "Answer: X"' in p: return _R(f"Let me compute: x = something.\nAnswer: {'ABCD'[(n // 7) % 4]}", th=5)
        if "Do not solve this yourself" in p:
            nums = [int(x) for x in re.findall(r"\d+", p.split("Do not solve")[0])]
            return _R(f"```python\nimport math\nanswer = {nums[0]} + {nums[1]} if len({nums!r}) > 1 else 0\n```")
        if "number only" in p: return _R(str(n % 50))
        if "Write each calculation" in p:
            nums = [int(x) for x in re.findall(r"\d+", p.split("Let's think")[0])]
            return _R(f"{nums[0]} + {nums[1]} = {nums[0] + nums[1]}\nFinal answer: {nums[0] + nums[1]}", th=3)
        if "NCA compliance assistant" in p:
            ids = re.findall(r"\d-\d{1,2}-(?:[PT]-)?\d{1,2}", p)
            cid = ids[0] if ids else "2-2-3"
            if "step by step" in p: return _R(f"1. Related: {cid}.\n2. Checks.\nFinal answer: {cid} requires this.", th=8)
            return _R(f"{cid}: requires this.", th=1)
        return _R("unexpected prompt")

os.environ["GEMINI_API_KEY"] = "A" * 39
os.environ["NCA_DIR"] = NCA_CLONE
os.chdir(tempfile.mkdtemp())
ns = {}
for tag, body in cells:
    if tag == "demo_ui":
        compile(body, tag, "exec"); continue           # gradio UI: compile only
    if tag == "check_model":
        ns["client"] = pytypes.SimpleNamespace(models=_Models())
    if tag == "core_llm":
        ns.update(SECONDS_BETWEEN_CALLS=0, REPO_RAW_BASE="", SAVE_TO_GITHUB=False)
    print(f"--- running [{tag}]")
    exec(body, ns)
    if tag == "setup_llm":
        ns["client"] = pytypes.SimpleNamespace(models=_Models())

# ---- checks ----
tc = SEEN_CONFIG[0].thinking_config
assert str(tc.thinking_level).endswith("MINIMAL"), tc
ec, en, fp, rp = ns["extract_choice"], ns["extract_number"], ns["final_part"], ns["run_program"]
assert ec("B") == "B" and ec("(C)") == "C" and ec("**D.**") == "D" and ec("blah\nAnswer: A") == "A"
assert ec("So the answer is (B).") == "B" and ec("A cat sat.\nThe answer is: **C**") == "C"
assert en("12 + 3 = 15\nFinal answer: 1,250") == 1250 and en("Final answer: $42.50") == 42.5 and en("42") == 42
assert fp("reasoning\nFinal answer: 2-2-3 requires MFA") == "2-2-3 requires MFA"
assert rp("```python\nanswer = 54 / 6\n```") == (9.0, None)
assert rp("```python\nimport os\nanswer=1\n```")[0] is None          # blocked module
assert rp("```python\nfrom sympy import symbols, Eq, solve\nC = symbols(\"C\")\nanswer = solve(Eq(C + 25, 45), C)[0]\n```") == (20.0, None)
assert rp("```python\nwhile True: pass\n```", seconds=1)[1].startswith("TimeoutError")
res = []
t = threading.Thread(target=lambda: res.append(rp("```python\nanswer = 2 ** 10\n```"))); t.start(); t.join()
assert res == [(1024.0, None)], res                                   # works off the main thread (Gradio)
out = ns["cot_or_not"](ns["PAM_EXAMPLE"], "Python tool", False)
print("PAM via tool:", out[0]); assert out[3].startswith("Our PAM vault")
out = ns["cot_or_not"](ns["NCA_EXAMPLE"], "Chain of thought", True)
print("NCA CoT:", out[0][:80]); assert "### Controls" in out[3]
assert len(ns["dfA"]) == 100 and len(ns["dfB"]) == 90 and len(ns["dfC"]) == 20
calls_first = dict(ns["CALLS"])
print("calls:", calls_first, "| cache entries:", len(ns["_cache"]))
for f in ns["FILES"]:
    assert os.path.exists(f), f
print("\nALL CHECKS PASSED")
