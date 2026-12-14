# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: modal, white-circle, nebius
- Team lead: @ash01825
- Branch of the public fork that holds the final code: work

## What changed and why

I post-trained NVIDIA Nemotron 3.5 Lightning with Halo to check whether the numbers in SEC filings and clinical-trial papers agree. Before each verdict the model writes a short Python script with a `run_python` tool, runs it in a local sandbox, and answers with a JSON verdict. Training was a rank-32 LoRA SFT on 2,133 verified two-turn audits, then offline GRPO on 1,300 groups with a deterministic verifier reward plus 0.15 × a White Circle policy score. Nothing under `halo/` changed; the work is in `scripts/competition/`. It matters because filings before release and trial tables with patient data can't go to a cloud API, and the base model gives a usable answer on fewer than half of such documents.

## Result

Error macro F1 on 408 held-out documents: 0.189 for the base model, 0.499 for mine. Mean of 3 seeds (42, 43, 44), thinking off, served with vLLM on 1× H200.

- Usable answers: 0.468 → 0.943
- False alarms on clean documents answered (lower is better): 0.336 → 0.279
- Rounding traps called CLEAN: 6 → 23 of 27 runs
- Verdict accuracy: 0.328 → 0.666
- GSM8K (200): 0.917 → 0.882 (worse)
- IFEval prompt strict (200): 0.733 → 0.602 (worse)

## How to reproduce

```bash
vllm serve ash01825/nemotron-3.5-lightning-auditor-grpo --tensor-parallel-size 1 --mamba-ssm-cache-dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --max-model-len 65536
python -m scripts.competition.eval_auditor --base-url http://localhost:8000/v1 --model ash01825/nemotron-3.5-lightning-auditor-grpo --dataset ash01825/halo-audit-eval --seed 42
```

One 80 GB GPU; measured on H200. About 20 minutes per seed for the 408 documents.

## What it builds on

Nothing beyond the third-party models and data listed in the writeup.

## Limits

IFEval drops 13 points and GSM8K 3.5 points against the base model with thinking off. The model finds a correct error in only 0 to 2 of the 8 real published errors per seed. False alarms on clean clinical papers stay at 33%, against 6% on filings. It flags differences that are explained only in footnotes outside the pasted excerpt. I did not train or test a thinking-on variant.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ash01825, 2026-12-09
