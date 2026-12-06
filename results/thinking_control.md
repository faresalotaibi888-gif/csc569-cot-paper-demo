# Hidden-thinking control test (6 Dec 2026)

Problem gsm8k-1158 (correct answer 7,300), direct prompt (DIRECT_NUM), model gemini-3.5-flash-lite, no cache.

| Thinking level | thoughts_token_count (raw) | Answer tokens | Answer | Time |
|---|---|---|---|---|
| MINIMAL | None | 5 | 33,400 (wrong) | 0.9 s |
| HIGH | 323 | 4 | 7,300 (correct) | 1.1 s |

The field is reported when the model thinks, so the zeros at MINIMAL in the main run are real "no thinking" readings.
In the main run, the cached MINIMAL answer to this problem was 409,400 (also wrong): answers vary between calls at the default temperature.
