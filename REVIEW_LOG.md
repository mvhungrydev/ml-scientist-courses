# Review log — Machine Learning Scientist courses and capstones

## How the review was done

1. **Structure checks on every file:** code fences balanced, every Python block parses, every exercise has a solution, "Next:" links correct.
2. **Fresh re-run of the code:** each chapter's lesson and solution code was pulled out of the final text and run from scratch (scikit-learn 1.9, pandas 3, XGBoost 3, PyTorch 2, spaCy 3.8, scikit-image 0.26, PySpark 4.3).
3. **Text against output:** every number or claim in the prose ("RMSE about 53", "the lasso zeros out 26 of 44") was checked against what the code actually printed.
4. **Read-through** of every course for conceptual errors, contradictions and outdated facts.

## What couldn't be re-run here

- **Course 13, Chapters 3–4** (Hugging Face models): the sandbox can't download from the Hub. Checked by reading only.
- **Course 17, Ex 2.3** (pretrained ResNet weights) and **Course 6's photo exercise**: they need downloads or your own files.
- **Course 12, Chapter 2** and **Course 17, Chapter 3** (RNN forecasting): they hit a 25-minute limit on this 2-core machine. Both were run when the courses were written, but not in this pass.
- **Capstones:** the reference code had already been tested when it was written (unit tests, the local pipeline). The AWS, EDGAR, Bedrock and Docker parts need your accounts. This pass read the prose and checked facts that might have changed.

---

## All files

- Fixed 6 code snippets that weren't valid Python: cheat sheets in Courses 9, 17 and 19, and starter stubs in Capstone 2.

## Course 1
- 2.4: the RMSE is 53, not 54 (two places).
- 2.5: replaced "95% of folds between" (a 2.5–97.5% quantile of only 6 fold scores means nothing) with the plain min–max range, and gave the exact fold range (0.22–0.58).

## Course 2
- 3.5: "70+ columns" → 70, the exact count.

## Course 3
- No errors found. All numbers match.

## Course 4
- 1.4: "Chapter 5 of Course 1" → Chapter 4 (Course 1 has four chapters).
- 2.3: the depth-4 tree was described as having "both errors moderate and fairly close". Its train/CV gap is actually 2.5 vs 3.7, so the text now says what the numbers show.

## Course 5
- 1.5: "Deep learning (Courses 13–17)" → Courses 16–17 plus Course 13's transformers. Courses 14 and 15 aren't deep learning.
- Ex 4.2: `add_indicator` gives exactly the same CV AUC (0.868) on or off, and the text now says so.

## Course 6
- Ex 1.3: the whitened values run from 0.7 to 3.3, not 3.4.
- Quiz Ch4, answer 5: removed a parenthetical that just restated the question.

## Course 7
- Ex 4.2: reconstruction error is *proportional to* the variance left out, not exactly equal to it.

## Course 8
- The data has 192 pickup zones. The text said "250 taxi zones" and "200+ levels"; both corrected.

## Course 9
- 1.4: the raw-sample model scores 0.625. "Barely better than guessing" was replaced with the number.

## Course 10
- 2.6: the text said the euro salary "is converted too". It isn't: the `[$,]` pattern leaves the € in place, so the value becomes NaN. Rewrote the note and renamed the misleading `salary_usd_only` flag to `salary_is_euro`. Ex 2.3 now asks you to strip € and convert.
- Ex 2.3: seniority bands are now stated exactly as `right=False` applies them (8 years = senior).

## Course 11
- No errors found. All numbers match.

## Course 12
- Ex 3.3: told you to "remove `max_iter` from the search space", but it was never in it, and the solution made a pointless copy of the dict. Clarified and simplified.

## Course 13
- Setup: downloads were described as "tens to a few hundred MB each", but several are 1–1.6 GB. Corrected, with a total of about 7 GB.
- 2.4: BoW product accuracy is 0.33 (the same as guessing) and TF-IDF is 0.40. The text said both were "barely above guessing".
- Ex 2.1: the example words ("month", "crack") didn't match the output. Replaced them with the actual words, plus a note on why "fruit" shows up.
- 4.7: added that a target word the tokenizer splits into pieces is scored by its first piece only.

## Course 14
- 1.2: the pipeline table listed a `morphologizer`, but `en_core_web_sm` doesn't have one. Table fixed.
- Ex 1.2: added a note that the model mislabels OpenAI (as a place) and Tesla (as a person).
- 4.3: the text said "Apple has become a PRODUCT", but in the run Apple stays an ORG. Paragraph rewritten.
- 4.5: the blank model labels "Please replace" (not "Please") as a product, and it also finds "StreamBox Mini". Corrected.

## Course 15
- Ex 1.3: the text said the social post scored easiest, but the product description does (the post has no full stop, so it counts as one long sentence).
- 2.3: the review was said to have no entities, but the small model tags "LOVED" as an ORG. Text now says so.
- 3.5: "usually costs nothing" — here `min_df`/`max_features` lowers CV accuracy from 0.897 to 0.879. Reworded.
- 4.3: "everything after the top match scores 0" was true for the habits talk, not the solar one. Clarified.
- Ex 4.3: the user recommendations are dreams plus building habits, not motivation.

## Course 16
- 4.4: removed a sentence that repeated the one before it.
- 4.5: the validation set is 86 rows, not 91 (two places).
- Quiz Ch4, Q2: without `eval()`, dropout makes predictions noisy, not "too small". PyTorch scales the outputs during training, so the average stays the same.

## Course 17
- Ex 1.2: ResidualNet has 8 linear layers, not 7.
- Ex 2.1: on the normal test set the plain model scores *higher* than the augmented one (0.90 vs 0.85). The claim about the rotated test set (augmentation holds up better) checks out.
- Ex 3.2: the statement said "three input features… (four features)"; it now says four.
- Ex 4.2: the lowest-recall digits are 8, 9 and 1, not 8, 9 and 3.

## Course 18
- 3.5: SLIC makes 144 superpixels, not 200 (`n_segments` is only a target).

## Course 19
- 2.1: `print(df.show())` printed a stray "None"; removed the `print`.
- Ex 1.3: at 11 MB, Parquet isn't faster than the CSV with an explicit schema (0.48 s vs 0.32 s). Reworded.

## Course 20
- Ex 2.2: the example spam and ham words didn't match the model's output. Replaced with the actual top words.
- Ex 4.2: on Spark 4, the exception you catch says `FAILED_EXECUTE_UDF`; the "Unseen label" message only appears in the log. Explanation added.

## Course 21
- Ex 2.1: the statement defined slow items as "mean daily sales under 10", but the solution uses the slowest third. The statement now matches the solution.
- Everything else matched, including the leaderboard shake-up, validation scores, ablation, blend and stack weights, and final scores.

## Capstone 1
- Milestone 6 said Lambda doesn't bill the first 10 seconds of init time. That was never true for container images, and since August 2025 it's not true for any Lambda function. Corrected.

## Capstones 2 and 3
- No errors found in the prose. The Bedrock Converse API and inference profiles, Titan v2 and MLflow 3 aliases are all current.
