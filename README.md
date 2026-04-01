# Lazarus Loop

Intrinsic self-correction for reasoning models via supervised fine-tuning on synthetic failure-repair traces.

Lazarus Loop trains a model to do something most language models are bad at by default: stop, critique its own draft, and then repair it. The project builds synthetic `(wrong draft -> critique -> correction)` traces, fine-tunes a base model with response-masked loss, and evaluates whether injecting a special `<|wait|>` token improves accuracy on math reasoning.

## Why this project exists

Reasoning models often exhibit a snowball failure mode:

- they make an early mistake,
- they continue reasoning as if the mistake were correct,
- they produce a polished but wrong final answer.

Many common mitigations improve outcomes by adding external scaffolding:

- rejection sampling,
- tree search,
- self-consistency,
- verifier reranking,
- tool-augmented pipelines.

Those methods can work well, but they usually increase inference complexity. Lazarus Loop explores a different angle: teach the model an internal repair behavior through supervised fine-tuning, then trigger that behavior at inference time with an explicit wait/backtrack token.

## Core idea

The project has three core ingredients:

1. Synthetic correction traces
   - Use an actor model to produce imperfect solutions.
   - Detect failures against ground truth.
   - Ask a teacher model to write a critique and corrected solution.

2. Response-masked loss
   - The wrong draft is included in the assistant turn.
   - Loss is masked up to and including `<|wait|>`.
   - The model learns the critique-and-fix behavior, not the mistake itself.

3. Compute injection at inference time
   - First generate a normal draft.
   - Then rebuild the prompt as `question + draft + <|wait|>`.
   - Ask the model to continue from that state and evaluate whether it fixes itself.

## What’s in the repo

The repository currently implements a compact end-to-end research pipeline:

- synthetic trace generation on GSM8K,
- LoRA-based SFT with custom masking,
- refined evaluation with continuation-only scoring,
- basic setup verification,
- regression tests for the highest-risk correctness paths.

Recent stabilization work also fixed several critical correctness issues:

- evaluation now scores only newly generated continuation tokens,
- refined evaluation no longer accidentally scores the prompt/draft blob,
- actor-output alignment is preserved even when generation retries or returns incomplete outputs,
- answer parsing is centralized and used consistently across generation and evaluation,
- training now supports a valid validation/early-stopping configuration.

## Pipeline overview

```text
GSM8K train split
    |
    v
Actor model (vLLM)
    |
    v
Draft solutions
    |
    +--> correct final answer -> golden trace
    |
    +--> incorrect final answer -> teacher critique + correction
                                    |
                                    v
                           correction trace

golden traces + correction traces
    |
    v
Response-masked SFT
    |
    v
Fine-tuned model with learned repair behavior
    |
    +--> normal generation: Pass@1
    |
    +--> question + draft + <|wait|>: Pass@Refined
```

## Repository layout

```text
lazarus-loop/
├── configs/
│   └── config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   └── ULTRA_IMPROVEMENT_PLAN.md
├── scripts/
│   ├── generate_traces.py
│   ├── train.py
│   ├── evaluate.py
│   └── verify_setup.py
├── src/
│   ├── answers.py
│   ├── collator.py
│   ├── config_parser.py
│   ├── dataset.py
│   ├── evaluation_utils.py
│   ├── generation_utils.py
│   ├── model.py
│   ├── training_utils.py
│   └── utils.py
├── tests/
│   ├── test_answers.py
│   ├── test_evaluation_flow.py
│   ├── test_generation_alignment.py
│   └── test_training_config.py
├── Makefile
├── requirements.txt
└── README.md
```

## Environment and hardware

### Minimum practical setup

- Python 3.10+
- PyTorch-compatible environment
- enough disk space for datasets, checkpoints, and logs

### Recommended setup for the full pipeline

- Linux with CUDA for the smoothest `vllm` and quantized training experience
- modern NVIDIA GPU with ample VRAM
- OpenAI API key for teacher critiques

### Important platform note

The repository is structured so parts of it can still be inspected and tested without the full GPU stack, but the complete data-generation workflow depends on optional packages that may not be available on all platforms:

- `vllm`
- `bitsandbytes`
- `unsloth`

Use `make verify` to see what is available in your current environment.

## Installation

### Core install

```bash
make install
```

### Development install

```bash
make install-dev
```

This adds development tools on top of the base requirements.

## Quick start

### 1. Verify the environment

```bash
make verify
```

This checks:

- required Python packages,
- optional acceleration packages,
- CUDA visibility,
- OpenAI API key presence,
- project module imports,
- config validity.

### 2. Set the teacher API key

```bash
export OPENAI_API_KEY="sk-..."
```

### 3. Generate synthetic traces

```bash
make data
```

This creates:

- `data/processed/lazarus_traces.json`
- `data/processed/generation_stats.json`

### 4. Fine-tune the model

```bash
make train
```

This creates:

- `checkpoints/final_model/`
- tokenizer artifacts,
- special-token metadata,
- saved training config

### 5. Evaluate repair behavior

```bash
make evaluate
```

This creates:

- `logs/evaluation_results.json`

### Run the entire pipeline

```bash
make all
```

## Testing

Run the regression suite with:

```bash
make test
```

The current tests focus on correctness-critical behavior:

- answer parsing,
- continuation-only evaluation,
- generation-result alignment,
- training config validation.

## How the training data is built

The data-generation pipeline lives in [scripts/generate_traces.py](/Users/vuductai/Documents/Projects/llm/Lazarus-Loop/scripts/generate_traces.py).

### Stage 1: Actor generation

An actor model generates candidate reasoning traces for training-set questions.

Goal:

- produce diverse drafts,
- induce some failures,
- collect both correct and incorrect examples.

### Stage 2: Final-answer filtering

Each actor output is parsed using shared answer logic from [src/answers.py](/Users/vuductai/Documents/Projects/llm/Lazarus-Loop/src/answers.py).

This is intentionally strict:

- substring matches are not treated as correct,
- the parser prefers explicit final-answer markers,
- numeric comparison is normalized,
- unparseable outputs are tracked and skipped.

### Stage 3: Teacher critique

For incorrect drafts, a teacher model writes:

- a short critique,
- a corrected step-by-step solution.

### Stage 4: Trace assembly

The final dataset mixes:

- golden traces
  - user question + correct answer
- correction traces
  - user question + wrong draft + `<|wait|>` + critique + correction

## Response-masked SFT

The custom masking logic lives in [src/collator.py](/Users/vuductai/Documents/Projects/llm/Lazarus-Loop/src/collator.py).

For correction traces:

- everything before and including `<|wait|>` is masked,
- only critique and correction contribute to loss.

For golden traces:

- the user prompt is masked,
- the assistant answer contributes to loss normally.

This helps the model learn:

- when to switch into self-repair mode,
- how to critique a faulty draft,
- how to finish with the corrected answer.

## Evaluation design

The evaluation path lives in [scripts/evaluate.py](/Users/vuductai/Documents/Projects/llm/Lazarus-Loop/scripts/evaluate.py) and shared helpers in [src/evaluation_utils.py](/Users/vuductai/Documents/Projects/llm/Lazarus-Loop/src/evaluation_utils.py).

### Standard pass

The model receives:

- question

and produces:

- a normal draft response

### Refined pass

The model receives:

- question,
- its own draft continuation,
- `<|wait|>`

and produces:

- a critique/correction continuation

### Important implementation detail

Evaluation now decodes only newly generated tokens. This matters because scoring the full prompt-plus-output tensor can accidentally let the prompt leak into answer extraction. The current implementation explicitly slices the continuation after the prompt length before parsing the final answer.

## Metrics

The evaluation script reports:

- `Pass@1`
  - accuracy of the standard draft
- `Pass@Refined`
  - accuracy after `<|wait|>` injection
- `Delta Accuracy`
  - `Pass@Refined - Pass@1`
- `Self-Correction Rate`
  - among initially wrong answers, how often refinement fixes them
- `False Positive Rate`
  - among initially correct answers, how often refinement breaks them

It also stores example-level outputs in the evaluation results JSON for inspection.

## Configuration

All runtime configuration is centralized in [configs/config.yaml](/Users/vuductai/Documents/Projects/llm/Lazarus-Loop/configs/config.yaml).

### Current config structure

```yaml
project:
  name: "lazarus-loop"
  seed: 42
  output_dir: "./checkpoints"
  logging_dir: "./logs"

model:
  base_model: "Qwen/Qwen-2.5-Math-7B-Instruct"
  max_seq_length: 2048
  load_in_4bit: true

lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  bias: "none"
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"

data:
  dataset_name: "gsm8k"
  subset: "main"
  num_failures_to_generate: 2000
  mix_ratio: 0.5
  teacher_model: "gpt-4o-mini"

training:
  batch_size: 2
  grad_accumulation_steps: 4
  warmup_steps: 50
  learning_rate: 2.0e-4
  num_epochs: 1
  logging_steps: 10
  optim: "adamw_8bit"
  weight_decay: 0.01
  lr_scheduler_type: "linear"
  special_token: "<|wait|>"
  enable_validation: true
  validation_split_ratio: 0.05
  enable_early_stopping: true
  early_stopping_patience: 3
  early_stopping_threshold: 0.01

evaluation:
  max_samples: 500
  save_examples: 50
  max_new_tokens: 512
```

### High-impact knobs

- `data.num_failures_to_generate`
  - controls synthetic dataset size
- `data.mix_ratio`
  - controls correction-vs-golden composition
- `training.special_token`
  - defines the self-repair trigger token
- `training.validation_split_ratio`
  - controls whether validation/eval-enabled training is active
- `training.enable_early_stopping`
  - enables best-model tracking and early stopping
- `evaluation.max_samples`
  - caps evaluation runtime
- `evaluation.max_new_tokens`
  - caps continuation length during evaluation

## Script reference

### `scripts/verify_setup.py`

Purpose:

- validate the local environment,
- confirm imports and config shape,
- report optional dependency availability.

### `scripts/generate_traces.py`

Purpose:

- load training data,
- run actor generation,
- filter outputs,
- call the teacher model,
- save mixed traces and generation stats.

### `scripts/train.py`

Purpose:

- load model/tokenizer,
- add and validate the wait token,
- format training data,
- split train/eval when configured,
- run SFT with the custom collator,
- save model artifacts.

### `scripts/evaluate.py`

Purpose:

- load the fine-tuned checkpoint,
- run draft generation,
- run refinement generation,
- compute aggregate metrics,
- save evaluation outputs.

## Source module reference

### `src/answers.py`

Shared answer parsing and comparison:

- extract final answers from model outputs,
- normalize numeric answers,
- compare predicted and gold answers consistently.

### `src/evaluation_utils.py`

Evaluation-specific helpers:

- decode continuation-only tokens,
- strip terminal markers,
- normalize drafts before refinement,
- isolate the refined body.

### `src/generation_utils.py`

Generation safety helpers:

- preserve prompt-to-output alignment,
- retry empty outputs,
- explicitly track missing/failed outputs.

### `src/training_utils.py`

Training-mode helpers:

- resolve validation and early-stopping mode,
- split train/eval datasets deterministically.

### `src/model.py`

Model-loading utilities:

- load via Unsloth when available,
- fall back to standard Transformers/PEFT,
- add the special token,
- sync pad-token behavior,
- validate tokenizer/model compatibility.

## Typical outputs

After a successful run, expect artifacts like:

```text
data/processed/lazarus_traces.json
data/processed/generation_stats.json
checkpoints/final_model/
logs/evaluation_results.json
```

## Practical notes

### About optional dependencies

This repo is intentionally usable in partial environments:

- unit tests can run without `vllm`,
- config validation can run without GPUs,
- core imports work even when acceleration packages are absent.

But the full research workflow still requires the appropriate backend stack.

### About training defaults

The current config enables:

- validation splitting,
- early stopping,
- example-limited evaluation.

Those defaults were chosen to make the training flow internally valid and easier to monitor.

### About metrics

Do not compare results from older versions of this codebase directly against the stabilized evaluation path without checking how scoring was implemented. Continuation-only decoding can change reported metrics because it removes prompt leakage and other accidental scoring artifacts.

## Troubleshooting

### `make verify` says `vllm` is missing

That means you can still inspect the codebase and run unit tests, but not the full trace-generation pipeline. Install `vllm` in a supported environment before running `make data`.

### `make data` fails with missing `OPENAI_API_KEY`

Set:

```bash
export OPENAI_API_KEY="sk-..."
```

### `make train` fails because traces are missing

Run:

```bash
make data
```

first.

### `make evaluate` fails because the checkpoint is missing

Run:

```bash
make train
```

first.

### Training is too slow or runs out of memory

Try reducing:

- `training.batch_size`
- `model.max_seq_length`

and increase:

- `training.grad_accumulation_steps`

to keep the effective batch size reasonable.

## Roadmap

The repo also includes a detailed improvement plan at [docs/ULTRA_IMPROVEMENT_PLAN.md](/Users/vuductai/Documents/Projects/llm/Lazarus-Loop/docs/ULTRA_IMPROVEMENT_PLAN.md). The next major directions are:

- stronger artifact schemas,
- richer reporting,
- thinner scripts and more modular pipelines,
- dataset adapters,
- teacher/backend abstraction,
- better smoke and integration testing.

## Contributing

A good contribution workflow is:

1. Run `make verify`
2. Run `make test`
3. Make your changes
4. Re-run the relevant script or tests
5. Update the README or config comments if behavior changed

## Citation

If you build on this project, cite the repository or adapt the following:

```bibtex
@software{lazarus_loop,
  title = {Lazarus Loop},
  author = {Lazarus Loop Contributors},
  year = {2026},
  note = {Intrinsic self-correction via supervised fine-tuning on synthetic repair traces}
}
```

## License

This repository is intended to be used under the project’s license terms. Add or update a dedicated `LICENSE` file if you plan to distribute it publicly.
