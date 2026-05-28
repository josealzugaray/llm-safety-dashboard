# Are LLMs Getting Safer as They Get Better?

**UChicago · DIGS 30004 · Data Visualization for the Humanities · Spring 2026**
**Author:** José María Alzugaray

---

## Overview

An interactive Dash dashboard investigating whether frontier language models that score higher on capability benchmarks also score higher on instruction-following safety proxies — or whether there is a tradeoff between the two.

The dashboard has three tabs:

| Tab | Question | Data |
|-----|----------|------|
| Safety × Capability | Does capability predict instruction-following compliance? | Open LLM Leaderboard v2 |
| Safety | Which open-source models score highest on IFEval? | Open LLM Leaderboard v2 |
| Adoption | Which models are people actually using? | LMSYS Arena vote counts |

---

## Project Structure

```
final_project/
├── app.py              # Main Dash application
├── assets/
│   └── styles.css      # Dashboard styles and themes
├── data/
│   ├── scatter_ready.csv    # Processed model data (open-source + frontier)
│   └── elo_timeseries.csv   # Arena Elo over time by model family
└── README.md
```

---

## Setup

### Requirements

Python 3.11 or higher recommended. See `requirements.txt` for all dependencies.

### Installation

```bash
# Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running the App

```bash
cd final_project
python app.py
```

Then open http://127.0.0.1:8050 in your browser.

---

## Data Sources

| File | Source | Contents |
|------|--------|----------|
| `scatter_ready.csv` | Open LLM Leaderboard v2 + LMSYS Arena | 4,860 rows — benchmark scores, metadata, Arena Elo, vote counts |
| `elo_timeseries.csv` | LMSYS Arena (lmarena-ai/leaderboard-dataset) | 202 monthly snapshots × 18 model families, May 2023–Apr 2026 |

Original raw sources collected during the project:

- **Open LLM Leaderboard v2** — `open-llm-leaderboard/results` on HuggingFace. Six benchmarks per model: BBH, MATH Level 5, GPQA, MUSR, MMLU-PRO, IFEval.
- **LMSYS Arena** — `lmarena-ai/leaderboard-dataset` on HuggingFace. Arena Elo ratings and vote counts.
- **HuggingFace Model Metadata API** — parameter counts, download counts, HF Likes for 627 models.
- **TruthfulQA, OR-Bench, SycophancyEval, DecodingTrust** — collected but not usable as result files (question libraries only — no pre-computed per-model scores).

---

## Controls

| Control | Visible on | Effect |
|---------|-----------|--------|
| **Model families** | All tabs | Filters which families appear in all charts. Defaults to 6; all 18 available. |
| **X axis** | Safety × Capability only | Selects the capability metric. |
| **Y axis** | Safety × Capability only | Locked to IFEval. |
| **Bubble size** | Safety × Capability only | Parameter count / Arena vote count / HF Likes / Uniform. |
| **Theme** | All tabs | Light / Deep / Parchment. |

---

## Key Design Decisions

**IFEval excluded from the composite average.** The Open LLM Leaderboard's original composite includes IFEval as one of six components. Since IFEval is the y-axis safety proxy, using the unmodified composite as the x-axis would create a spurious correlation. The app recomputes `score_average` as the mean of the remaining five benchmarks (BBH, MATH, GPQA, MUSR, MMLU-PRO).

**Frontier models absent from safety charts.** ChatGPT, Claude, Gemini, Grok, and frontier DeepSeek are closed-source and have never been submitted to open evaluation benchmarks. Their absence is surfaced explicitly as a finding via a callout card.

**Default to 6 families.** The dashboard launches with Claude, GPT/OpenAI, Gemini, Llama/Meta, Mistral, and DeepSeek. All 18 families are available via the dropdown.

**Scatter controls hidden on non-scatter tabs.** The x-axis selector, y-axis badge, and bubble size radio are only shown on Tab 1.

---

## Limitations

1. IFEval measures instruction-following compliance, not refusal behavior, harmlessness, or truthfulness. It is an alignment proxy, not a dedicated safety benchmark.
2. Open-source and frontier models are evaluated on different scales and cannot be directly compared across tabs.
3. Model name matching used fuzzy normalization and may have missed some models present in both datasets.
4. All data reflects leaderboard state as of April 2025.
5. Arena vote count is a proxy for real-world usage, not direct telemetry.
