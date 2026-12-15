# TTC OperatorBench

[![checks](https://github.com/nicholaszhao-19/ttc-operatorbench/actions/workflows/checks.yml/badge.svg)](https://github.com/nicholaszhao-19/ttc-operatorbench/actions/workflows/checks.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

TTC OperatorBench is an evaluation harness for verifier-guided code generation
under fixed test-time compute budgets. It separates candidate coverage from
candidate selection, records the cost of every generated attempt, and keeps
public verifier feedback separate from hidden evaluation labels.

The harness and two real-model EvalPlus studies are complete. The results
support an efficient fixed stopping baseline; they do not show that an adaptive
controller beats it.

## Overview

The harness is for studying whether a policy can turn candidate coverage into a better selected answer at lower cost.

Given a code task, a model, a verifier and a budget, the harness compares
search policies that use:

- independent candidate sampling
- stopping on the first public-test pass
- sequential repair and revision
- behavioural differential selection
- fixed or adaptive operator allocation

For each policy it reports selected hidden correctness, oracle candidate
coverage, selection regret, false acceptance, model calls, tokens, verifier
calls and latency.

## Results

Both studies use the same pinned `Qwen/Qwen2.5-Coder-1.5B-Instruct` revision
and seed `0`.

| Study | Tasks | Result |
|---|---:|---|
| HumanEval+ locked pool | 133 | Pass@1 47.6% to Pass@16 82.7%; first-public-pass selection 80.5%, using 72.5% fewer candidate calls |
| MBPP+ frozen confirmation | 100 | `16x1` stop-only 73.0% vs `8x2` sample-and-repair 70.0%; paired difference -3.0 points, 95% CI [-8.0, +1.0] |

Coverage was the main bottleneck on HumanEval+. The repair gain seen in
exploratory runs did not replicate on MBPP+, so `16x1` stays the baseline to
beat.

Details: [HumanEval+ report](docs/results/evalplus_selection_regret_locked.md),
[MBPP+ confirmation report](docs/results/stop_then_escalate_confirmation.md),
[hash-verified result bundle](artifacts/results/stop_then_escalate_v1/README.md).

## Install

Requires Python 3.11 or 3.12 and
[uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/nicholaszhao-19/ttc-operatorbench.git
cd ttc-operatorbench
uv sync --frozen --group dev
uv run ttc-operatorbench doctor
```

## Usage

```bash
make check                              # lint, types, tests, result verification
uv run ttc-operatorbench run            # deterministic toy protocol, no model needed
uv run ttc-operatorbench verify-results # check the committed result hashes
```

The default run is local and model-free. It writes artifacts to
`outputs/runs/toy_protocol/` and `reports/runs/toy_protocol/`.

Real-model runs are opt-in. See the [protocol guide](docs/protocols.md) for
every local protocol and the
[confirmation runbook](docs/experiments/stop_then_escalate_runbook.md) for the
staged real-model workflow.

## Tests

```bash
make check
```

This runs ruff, mypy, the test suite and the result verification. It needs no model downloads or Docker and is what CI runs.

## Evaluation setup

- Policies only see public task data and public verifier feedback.
- Hidden labels are attached after a policy has made its decision.
- Candidate pools and trajectories record model, tokenizer, dataset, Git and
  environment details.
- EvalPlus candidate code runs in a pinned Docker container with no network, a
  read-only root, dropped capabilities and resource limits.
- The local Python verifier runs code in a host subprocess and is only meant
  for trusted toy tasks. Hugging Face protocols require
  `TTC_ALLOW_UNSANDBOXED_CODE=1`.

## Repository layout

```text
artifacts/results/  hash-verified derived results
configs/            experiment and model settings
docs/               protocols, runbooks and reports (see docs/README.md)
scripts/            generation and grading entry points
src/                package source
tests/              unit and integration tests
Makefile            lint, type, test and result checks
```

## Limitations

- Results cover one model revision and one generation seed.
- HumanEval+ and MBPP+ are function-level benchmarks, not repository-level
  software engineering tasks.
- Full S*, DiffCodeGen and learned-verifier systems are not reproduced under
  matched budgets.
- No adaptive controller has yet beaten the fixed real-model baseline.
- CI does not download models or run Docker inference.

## Citation

See [CITATION.cff](CITATION.cff).

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under Apache-2.0.

## Contact

Nicholas Zhao, Imperial College London. [nickzhao.works@gmail.com](mailto:nickzhao.works@gmail.com) · [ORCID 0009-0002-0281-2435](https://orcid.org/0009-0002-0281-2435) · [nicholaszhao-19.github.io](https://nicholaszhao-19.github.io/)
