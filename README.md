# Swiggy Care Copilot (implementation scaffold)

## Overview
Synthetic food-delivery care pipeline with cleaning, feature engineering, customer segmentation, baseline refund modelling, ticket classification, policy retrieval, memory, agent, and local API.

**Status:** This is an implementation scaffold, NOT a completed or graded Parts A-F submission. It needs the exact generator from the assignment, complete experiments, verified metrics, and report writing. The current model_v2 is an untuned random forest placeholder; the threshold is not optimized. Do not report the results as final.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to reproduce
1. Paste the assignment's generator **unchanged** into `src/generate_data.py` (not included in this scaffold).
2. `python src/generate_data.py`
3. `python -m src.prepare`
4. `python -c "from src.rag import build_store; build_store()"`
5. `uvicorn app:app --host 127.0.0.1 --port 8000`

## Repository layout
`src/` reusable modules; `data/raw/` generator output; `data/processed/` derived tables; `models/` trained artifacts; `docs/` reports; `prompts/` system prompt; `app.py` API.

## Versions used
Pinned target versions are in `requirements.txt`; run `python --version` and `pip freeze` in your own environment and record actual versions.

## Results summary
Not yet measured. Generate and validate from local runs.

## Model card
Intended for synthetic research and human-assisted care triage only, not automatic refund denial. No real customer data. Threshold and fairness have not been validated.

## Monitoring and retraining
Track refund rate (investigate >2 percentage point shift), delay distribution (investigate >20% shift in median), and ticket category mix (investigate >10 percentage point shift).

## Versioning
Track code and text reports in Git; version larger data and model binaries with DVC if needed. Code without exact training data cannot reproduce model artifacts.

## Responsible AI checklist
- Data representativeness: not met, synthetic only.
- Missing data and outliers handled: implemented in `src/data.py`, pending audit.
- Bias evaluated on all groups: not met.
- Stability under cross-validation: not met.
- Explainability: not met.
- Privacy: no real data in supplied generator.
- Human oversight: required for high-risk decisions.
- Continuous monitoring: proposed, not deployed.
