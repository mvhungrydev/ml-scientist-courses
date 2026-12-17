# Machine Learning Scientist with Python — self-study courses

My own course materials for a machine learning curriculum: 21 courses plus 3 capstone projects. Each course is a single Markdown file with full lessons, staged exercises (starter code with TODOs, hints and full solutions), quizzes, a course project, a cheat sheet and a glossary.

## Layout

```
TRACK_GUIDE.md      overview of the track and how the courses fit together
REVIEW_LOG.md       errors found and fixed in the review pass, by course
courses/            01–21, one .md file per course
capstones/
  capstone-1-diamond-price-service/   prediction service on AWS (FastAPI, Lambda, Terraform)
  capstone-2-docqa-10k/               document Q&A (RAG) over SEC 10-K filings with Bedrock
  capstone-3-retrain-pipeline/        self-retraining forecasting pipeline with MLflow
```

Each capstone folder has the guide (`README.md`) and a tested `reference-code/` solution. Try the milestones yourself before you look at the reference code.

## Order

| # | Course | # | Course |
|---|---|---|---|
| 01 | Supervised Learning with scikit-learn | 12 | Hyperparameter Tuning |
| 02 | Unsupervised Learning | 13 | Natural Language Processing |
| 03 | Linear Classifiers | 14 | NLP with spaCy |
| 04 | Tree-Based Models | 15 | Feature Engineering for NLP |
| 05 | Extreme Gradient Boosting (XGBoost) | 16 | Intro to Deep Learning with PyTorch |
| 06 | Cluster Analysis | 17 | Intermediate Deep Learning with PyTorch |
| 07 | Dimensionality Reduction | 18 | Image Processing |
| 08 | Preprocessing for ML | 19 | Introduction to PySpark |
| 09 | ML for Time Series | 20 | Machine Learning with PySpark |
| 10 | Feature Engineering for ML | 21 | Winning a Kaggle Competition |
| 11 | Model Validation | | then Capstones 1–3 |

## Notes

- The code was written and tested against scikit-learn 1.9, pandas 3, XGBoost 3, PyTorch 2, spaCy 3.8, scikit-image 0.26 and PySpark 4.3.
- The capstones' `.github/workflows` files sit inside each capstone's folder. GitHub only runs workflows from the repo's root `.github/`, so copy a capstone into its own repo, or move its workflow up, if you want CI to run.
