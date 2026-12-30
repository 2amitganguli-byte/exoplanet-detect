# Exoplanet Detection Capstone

An educational transit-photometry project using Kepler light curves, DuckDB, pandas, and an interactive dashboard.

## Run the dashboard

Create the database with `.venv/bin/python src/ingest.py`, then build its feature table with `.venv/bin/python -m src.features`. Start the dashboard from the project root:

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

The dashboard displays observational indices rather than physical time. Candidate rankings are exploratory and do not confirm exoplanets. Rebuild the feature table after changing the raw data or feature settings, then use the dashboard's Reload data button.
