# ForgeAI Critic-Optimizer Iteration Logs

| Iteration | Target Failure Category | Change Applied | Failures Addressed | Score Before -> After | Delta | Latency (ms) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | `prompt_defect` | Appended factual precision & verbatim figure extraction instruction to system_prompt and bumped top_k (3->4). | Q17 | 95.7% -> 95.7% | +0.0% | 0.0 |
| 2 | `prompt_defect` | Reduced chunk_size (420->320) to isolate fine-grained policy figures missed in larger passages. | Q17 | 95.7% -> 95.7% | +0.0% | 0.0 |

## Detailed Rationale per Iteration

### Iteration 1 — `prompt_defect`
- **Change:** Appended factual precision & verbatim figure extraction instruction to system_prompt and bumped top_k (3->4).
- **Why:** Right documents were retrieved, but key expected figures/facts were omitted from the answer.
- **Targeted Cases:** Q17
- **Impact:** 95.7% -> 95.7% (+0.0%)

### Iteration 2 — `prompt_defect`
- **Change:** Reduced chunk_size (420->320) to isolate fine-grained policy figures missed in larger passages.
- **Why:** Prompt precision directive was already applied; narrowing chunk granularity targets missed figures.
- **Targeted Cases:** Q17
- **Impact:** 95.7% -> 95.7% (+0.0%)
