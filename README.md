# Predicting Aswesuma receipt in Sri Lanka

CM3720 Machine Learning continuous assessment. The project predicts whether a Sri Lankan household receives the
Aswesuma welfare transfer from simple household characteristics (housing, assets, education, work, debt, shocks),
and wraps the final model in a Streamlit app.

## Links

| What | Link |
|---|---|
| Code (GitHub) | https://github.com/ranathungaWK/aswesuma-targeting |
| Published dataset (Hugging Face) | https://huggingface.co/datasets/ranathungaWK/sri-lanka-aswesuma-household-features |
| Source survey | https://doi.org/10.7910/DVN/FH0DSN |
| Deployed app (Streamlit) | https://aswesuma-targeting-ranathungawk.streamlit.app/ |

## Data

The data come from the BRIGHT Integrated Household Survey of Sri Lanka 2024-25 (IFPRI, CC BY 4.0, 6,847 households):

> International Food Policy Research Institute (IFPRI). 2026. BRIGHT Integrated Household Survey of Sri Lanka, 2024-2025. Harvard Dataverse. https://doi.org/10.7910/DVN/FH0DSN

- The raw survey files are not in this repository. Download them from the DOI above if you want to rebuild the table.
- The cleaned household table (77 features, two targets, weights and an opaque cluster id) is published on Hugging Face with a data card.
- IFPRI terms apply: aggregated analysis only, never re-identify households.

## What was done

- Target: a household is positive if it has an Aswesuma row in the survey's cash transfer module (2,041 of 6,847, 29.8%).
- Features: 77 household-level features. Receipt, other transfers, spending, food insecurity, income amounts, weights, IDs, ethnicity and religion are excluded.
- Validation: 20% of village-sized sampling groups per district are held out; training uses 5-fold grouped cross-validation.
- Models: majority baseline, tuned logistic regression, LightGBM, XGBoost and CatBoost (Optuna, 30 trials each), plus voting and stacking.
- Final model: LightGBM. The rule fixed beforehand (best single model by cross-validated PR-AUC) picked CatBoost, but LightGBM was chosen instead after the hold-out was seen. This is a post-hoc choice, noted in `journal/DECISIONS.md` (R2). The two are tied in cross-validation.
- Results on the hold-out: ROC-AUC 0.82, PR-AUC 0.65. Flagging the top 29.1% of households reaches about 55% of actual recipients. A tuned logistic regression performs about as well, which is reported openly.

## Repository layout

| Path | Contents |
|---|---|
| `app/app.py` | Streamlit app |
| `src/build_dataset.py` | Builds the household table from the raw survey |
| `src/modeling.py` | Models, ensembles, metrics, calibration, bootstrap |
| `src/prepare_release.py` | Builds the public dataset and its data card |
| `notebooks/aswesuma_ml_pipeline.ipynb` | The full ML process (jupytext pair `.py`) |
| `models/` | Saved final model and feature schema |
| `reports/` | Report, figures and metrics |
| `journal/` | Log of every modelling decision |
| `tests/` | Tests for the dataset build |

## Run the app

Python 3.11 is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate on macOS or Linux
pip install -r requirements.txt
streamlit run app/app.py
```

The app opens at http://localhost:8501. Enter household details, and the sidebar shows the likelihood of receiving
Aswesuma, whether the household is in the flagged top 29.1%, and the main reasons (SHAP).

## Reproduce the analysis

```bash
pip install -r requirements-dev.txt
# place the raw BRIGHT files in BRIGHT_SriLanka_2024_2025/Data/
python src/build_dataset.py
python -m pytest tests
jupyter nbconvert --to notebook --execute notebooks/aswesuma_ml_pipeline.ipynb
```

## Ship a new model

A new model goes live only after it beats the current one. Streamlit Cloud redeploys from `main`, so the check runs on a pull request first.

1. Retrain with the pinned versions in `requirements-dev.txt`. Keep the 1,443 households in `eval/holdout.csv` out of training, or the check scores the model on its own training data.
2. Replace `models/aswesuma_model.joblib` and `models/schema.json`, and update `reports/metrics.json` and the figures.
3. Push a branch and open a pull request into `main`.
4. The Action `Model check` (`.github/workflows/model-check.yml`) compares the new model with the live one on `eval/holdout.csv`. It passes only if PR-AUC is strictly higher, the feature list is unchanged, the scores are valid probabilities, `metrics.json` was updated, and both app pages open.
5. If it passes, merge. Streamlit rebuilds from `main` and the app switches to the new model within a few minutes.

Run the same check locally: `python scripts/compare_models.py OLD.joblib NEW.joblib`.

## Limits

- Receipt is not eligibility: the survey has no application or rejection data, and answers are self-reported.
- One survey round (November 2024 to March 2025), so patterns may drift.
- Some districts have fewer than 100 households.
- The app is a classroom prototype and must not be used for real eligibility decisions.
