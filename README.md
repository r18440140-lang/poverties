# Poverty & Decent Work Analytics — Streamlit Web Application

This project turns the analysis in `FinalProject (2).ipynb` into a Streamlit web application.

## Included analysis

### Poverty dataset
- Descriptive analytics for regional records (`Geo_Level == 1`)
- Bar chart of `Poor_Families_2021` by region
- Donut chart grouping regions with less than 3% into Others
- Scatter plot of `Threshold_2021` vs `Poor_Families_2021` (default filter: 85 and above)
- Predictive target: `High_Poverty_2021`
- Default predictors: `Region`, `Geo_Level`, `Threshold_2018`, `Poor_Families_2018`, `CV_2018`, `SE_2018`, `CI_Lower_2018`, `CI_Upper_2018`
- Gaussian Naive Bayes and Decision Tree
- Comparison matrix (Accuracy, Precision, Recall, F1-Score)
- ROC curves, AUC, confusion matrices and classification report

### Decent Work dataset
- Uses `Decent_Work_Statistics_Processed.csv`
- Creates `High_Unemployment` from whether `Unemployment Rate` is above the dataset median
- Excludes `Unemployment Rate` and `Employment Rate` from predictors, following the notebook
- Gaussian Naive Bayes, Decision Tree, Logistic Regression and Random Forest
- Model comparison, ROC curves and four confusion matrices

## Files
- `app.py` — Streamlit web application
- `requirements.txt` — Python dependencies
- `README.md` — setup and deployment guide
- `.gitignore` — excludes virtual environments and local secrets
- `packages.txt` — optional system package list (empty; no apt packages required)

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment (recommended):

   Windows:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

   macOS/Linux:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Start Streamlit:
   ```bash
   streamlit run app.py
   ```

## Upload to GitHub

1. Sign in to GitHub and create a new repository, e.g. `poverty-decent-work-analytics`.
2. Extract this ZIP file on your computer.
3. Upload the contents of the `poverty_decent_work_streamlit` folder to the root of the GitHub repository. Do not upload the ZIP as the only repository file.
4. Commit the files to the `main` branch.
5. Confirm that `app.py` and `requirements.txt` are visible at the repository root.

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in using GitHub.
2. Choose **Create app**.
3. Select your repository, branch `main`, and main file path `app.py`.
4. Select **Deploy**.
5. Wait for dependency installation and app startup. Streamlit will install packages listed in `requirements.txt`.
6. When deployment succeeds, Streamlit provides your public app URL.

## Dataset loading

By default, the app downloads the CSV files from the GitHub repositories referenced in the notebook:

- Poverty: `https://github.com/r18440140-lang/poverties`
- Decent Work: `https://github.com/girlyflores21/Decent_Work_Statistics`

If GitHub download is unavailable, use the corresponding CSV upload control in the sidebar:

- `poverty_dataset_clean.csv`
- `Decent_Work_Statistics_Processed.csv`

The files are not bundled into this ZIP because the notebook downloads them from GitHub at runtime.

## Modeling note

The notebook's Poverty cells search different random seeds in an attempt to reach selected metric thresholds. This app instead uses one shared stratified train/test split for the Poverty models. This avoids selecting a split because it produces a desired score and makes model comparisons more transparent. Consequently, results may differ from the notebook output.

This is an educational classification application. Its predictions are not official government statistics, a causal explanation, or a formal forecast.
