# ResearchPulse — Personal Contribution Checklist

Confirm or correct every item **before** sending the paper or summary to your professor. Items marked ⚠ appear as yellow-highlighted placeholders in the documents.

## 1. Identity and affiliation
- [x] Author name: Palak Aitwani (provided by the student, December 2026).
- [x] Affiliation: Bennett University, Greater Noida, Uttar Pradesh, India.
- [x] Faculty guide: Dr. Anurag Choubey — listed as *faculty guide*, not as co-author.
- [ ] Optional: programme / year of study, if your professor or the fellowship application expects it.
- [ ] Confirm with Dr. Choubey that he is happy to be named as faculty guide on the working paper.

## 2. What you personally did (the repository cannot show this)
The git history has a single commit ("Initial commit: ResearchPulse ML research project", 2026-12-02), so authorship of individual files cannot be determined. State honestly, for each item, whether you did it yourself, did it with AI assistance, or it was done by AI under your direction:
- [ ] Conceiving the research question and the four hypotheses (H1–H4 in README.md).
- [ ] Choosing OpenAlex, the AI subfield, the 5 % sampling design and the 2013–2025 window.
- [ ] Data collection code (`src/data_collection.py`) and cleaning (`src/preprocessing.py`).
- [ ] Embedding, clustering and topic-labelling code (`src/embeddings.py`, `src/clustering.py`, `src/topic_analysis.py`).
- [ ] Temporal/semantic features, Emergence Score and forecasting code (`src/temporal_features.py`, `src/emergence_scoring.py`, `src/modeling.py`).
- [ ] Streamlit dashboard (`app.py`) and its deployment.
- [ ] Notebooks and observations (`notebooks/`), `docs/methodology.md`, `docs/limitations.md`, README.
- [ ] Running the original pipeline and producing `results/` (note: only notebook 03 contains executed outputs).
- [ ] Collecting the second, independent sample (`data/raw/openalex_ai_works_independent.jsonl`, 2026-12-03).
- [ ] The paper and the professor summary say that your individual contributions to the original pipeline (and, in the paper, dashboard and analysis) "are not fully established by the project's Git history". If you can state them accurately, add them in `build_scripts/build_documents.py` and rebuild; do not claim code that was AI-generated as independently written.

## 3. Phase 1 experiment (documented in this working session)
These are recorded in the session and in `experiments/classification/PROTOCOL.md`; confirm the paper's wording is acceptable:
- [ ] The AI assistant (Claude) audited the repository, drafted the protocol, wrote the experiment code and 78 tests, ran the approved experiment and drafted the paper.
- [ ] You approved Protocol v3 and the run on 12 December 2026, and chose among design options (share-based 20 % label, binary NDCG, excluding `oa_diversity`, no new data).
- [ ] You required the statistical corrections listed in the paper (Holm on p-values, exact random null, threshold algorithm, feature audit, removal of the noise ceiling, temporal-dependence wording, LR-parameter and S1 checks).
- [ ] You have read and understood the methods well enough to explain them to your professor.

## 4. Availability and links
- [ ] `experiments/classification/` (code, protocol, tests, run directory) is **untracked** in git, and on 12 December 2026 the public GitHub API returned 404 for `experiments/` in `palakkaitwani58/researchpulse-ai-trends`. The paper states that the results cannot yet be reproduced from the public repository; if you push the directory, update the *Data and Code Availability* paragraph.
- [ ] ⚠ Dashboard link: on 12 December 2026 an anonymous visit to the app URL was redirected (HTTP 303) to a Streamlit sign-in page (share.streamlit.io/-/auth/app). Check the app's sharing settings so your professor can open it without an account, or remove the link.
- [ ] README.md still names the repository `palakkaitwani58/ResearchPulse`; the remote is `palakkaitwani58/researchpulse-ai-trends`.
- [ ] Decide whether to commit your pending one-line change to `app.py` (UTF-8 fix) — not touched by this work.

## 5. Content you should be comfortable defending
- [ ] The paper states that the only supported improvement is over a below-chance baseline, and that no model beat trend extrapolation.
- [ ] The paper states that STT, EmergeDETR, LSTM, DLinear and TFT were **not** implemented.
- [ ] The paper is labelled a working paper, not peer-reviewed.
- [ ] Known output defect: the run's `README.md` was written in cp1252 (two characters display as �); results files are unaffected.
- [ ] Known discrepancies in the original README (e.g. 69 vs. 67 duplicate titles; "executed" notebooks) — the paper uses the values in the saved result files.

