# MemSat

MemSat is an experimental harness for measuring how answer accuracy and retrieved
evidence change with retrieval depth `K` and per-session context budget `B` on
 conversational long-term memory benchmarks.

The repository contains the production harness under [`msat/`](msat/) and the
conference manuscript, figures, and replication package under [`paper/`](paper/).

## Release

The manuscript version is **v1.0.2**; see the [release notes](.github/release-notes/v1.0.2.md).

The latest published release is [MemSat v1.0.1](https://github.com/Celestial-0/MemSat/releases/tag/v1.0.1).
Download the [compiled manuscript PDF](https://github.com/Celestial-0/MemSat/releases/download/v1.0.1/MemSat.pdf)
or read the [release notes](.github/release-notes/v1.0.1.md).

## Layout

- `msat/` — Python CLI, configuration bundle, analysis code, tests, and committed result artifacts.
- `paper/` — LaTeX source, figures, compiled PDF, and a self-contained replication package.

## Requirements

- Python 3.12 and `uv`.
- Local benchmark data supplied with `--data` at run time.
- [Tectonic](https://tectonic-typesetting.github.io/) for PDF compilation (used by `msat paper`).

## CLI overview

Run commands from `msat/`, for example:

```sh
cd msat
uv run --no-sync msat --help
```

| Command | Purpose | Common options |
| --- | --- | --- |
| `validate-config` | Check required config fields and reader count | `--hash` |
| `estimate-power` | Simulate power for the interaction term | `--profile`, `--sims`, `--seed`, `--out` |
| `ceiling` | Compute `ceiling(K)`, `partial(K)`, `K*`, feasibility | `--by-type`, `--verify`, `--out` |
| `data-lock` | Write or verify SHA-256 locks for raw benchmark files | `--verify`, `--lock` |
| `build-manifest` | Build the Condition manifest and execution plan | `--profile`, `--out`, `--corpus`, `--limit` |
| `run` | Execute one ladder rung through the durable runner | `--profile`, `--rung`, `--plan`, `--results`, `--resume`, `--dry-run`, `--data` |
| `status` | Print the completion ledger and ladder state | `--ladder/--no-ladder`, `--results` |
| `score` | Re-score stored responses without model calls | `--profile`, `--metric`, `--gold`, `--results` |
| `judge-audit` | Audit repeated judge verdicts | `--verdicts`, `--human`, `--out` |
| `analyze` | Validate observations and fit the declared models offline | `--profile`, `--outcome`, `--bootstrap`, `--check` |
| `figures` | Regenerate figures from run artifacts | `--scores`, `--ceiling`, `--metric`, `--out` |
| `paper` | Build manuscript artifacts from stored analysis results | `--out` |
| `report-reader-capacity` | Report servable prompt depth per reader | `--config`, `--out` |
| `hardware-delta` | Plan or compare a cross-hardware probe | `--against`, `--probe/--compare`, `--n` |
| `vram` | Estimate a checkpoint's VRAM requirement | `--tokens`, `--quant`, `--card` |

Use `msat <command> --help` for the complete option list of any command.

## Typical workflow

```sh
# 1. Preflight
uv run --no-sync msat validate-config --hash
uv run --no-sync msat ceiling --verify --out work
uv run --no-sync msat estimate-power --profile full --out work

# 2. Plan and run the ladder
uv run --no-sync msat build-manifest --profile fast --out work/manifest_fast.json
uv run --no-sync msat run r_fast --profile fast --rung negative \
  --plan work/manifest_fast.json --results work/runs --data ../Research/context/raw
uv run --no-sync msat run r_fast --profile fast --rung baselines \
  --plan work/manifest_fast.json --results work/runs --data ../Research/context/raw
uv run --no-sync msat run r_fast --profile fast --rung crossed \
  --plan work/manifest_fast.json --results work/runs --data ../Research/context/raw

# 3. Score, analyse, and build figures
uv run --no-sync msat score r_fast --profile fast --metric em \
  --gold ../Research/context/raw/lme_oracle.json --results work/runs
uv run --no-sync msat analyze r_fast --profile fast --outcome em --results work/runs
uv run --no-sync msat figures --out ../paper/figures \
  --scores work/runs/r_fast/scores.parquet --ceiling results/ceiling.json --metric em

# 4. Build the manuscript
uv run --no-sync msat paper --out ../paper/build
```

## Pipeline

```mermaid
flowchart LR
  C[Config bundle] --> V[validate-config]
  V --> P[estimate-power / ceiling]
  P --> M[build-manifest]
  M --> N[run: negative]
  N --> B[run: baselines]
  B --> X[run: crossed]
  X --> S[score]
  S --> A[analyze]
  A --> F[figures]
  A --> PP[paper]
```

The ladder is ordered by what a failure costs: the negative control must collapse,
the baselines must render, and only then may the crossed grid run. A rejected cell
is reported, never silently truncated.

## Replication

The [`paper/reproduction/`](paper/reproduction/) package contains derived question and
pilot records plus a replay script. From the repository root:

```sh
uv run --no-project --python 3.12 --with-requirements paper/reproduction/requirements.txt \
  python paper/reproduction/replay.py
```

The replay script uses Plotly and Kaleido to regenerate all six manuscript
figures as opaque 600 dpi PNGs. Kaleido requires Chrome; install it with
`uv run --no-project --python 3.12 --with-requirements paper/reproduction/requirements.txt plotly_get_chrome`
if Chrome is not already installed. The script keeps `paper/src/figures/`,
`paper/figures/`, and the existing `paper/overleaf/fig/` folder synchronized.
All manuscript figure references use PNG files.
Each figure exports in a separate worker with a 45-second timeout. Progress and
timings appear on stderr, while stdout contains only the replayed analysis JSON.

To compile the paper, run `tectonic -X build` from `paper/`. The output is
`paper/build/MemSat/MemSat.pdf`. For Overleaf, upload `main.tex`, `refs.bib`,
and `fig/` from `paper/overleaf/`, or upload `paper/overleaf/MemSat-overleaf.zip`.
Select `main.tex` as the main document and use pdfLaTeX.
