# Weekly report cross-check (Weeks 5–10)

This mapping shows where the report items are represented in the supplied project. It does **not** prove that the student personally completed or demonstrated each task; run the app and tests before describing them as verified.

| Week | Reported work | Project evidence / check |
|---|---|---|
| 5 | CSV upload, X/Y/Z validation, sample CSV use, invalid-column errors | `app.py`: uploader, `normalize_columns()`, error handling; demo CSVs included |
| 6 | Activity labels and prediction table for six classes | `app.py`: `predict_windows()` and results table; `train_model.py`: six labels |
| 7 | Better dashboard, X/Y/Z graphs, labels, activity distribution | `app.py`: separate axis charts, labelled prediction table, bar chart |
| 8 | Test multiple CSVs, check prediction workflow and input issues | `test_project.py`, walking and mixed demo CSVs; run tests and test both demos manually |
| 9 | Document objective, technologies, six labels, synthetic-data limitation | `README.md` and this mapping |
| 10 | Review workflow, organize files, prepare demo, note limitations | README setup/workflow, `DEMO_SCRIPT.md`, organized project files; run dashboard before claiming live demo |

## Verification checklist before submission
- [ ] Install dependencies successfully.
- [ ] Run `python train_model.py` successfully.
- [ ] Run `python -m unittest test_project.py` and confirm all tests pass.
- [ ] Run `streamlit run app.py`.
- [ ] Test `walking_sample_imu.csv`.
- [ ] Test `mixed_imu_demo.csv`.
- [ ] Upload one valid CSV and one CSV missing an axis to confirm the error message.
- [ ] Capture genuine screenshots from the running application.
- [ ] Explain that the data is synthetic and the system is not a clinical diagnostic tool.
