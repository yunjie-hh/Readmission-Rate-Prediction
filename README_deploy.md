# Project 4 Python Shiny Bonus App

This app is an interactive dashboard for the 30-day hospital readmission prediction project.

## Files needed

- `app.py`
- `requirements.txt`
- `diabetic_data_cleaned.csv`

## Run locally

```bash
pip install -r requirements.txt
shiny run --reload app.py
```

## Deploy to shinyapps.io

```bash
pip install rsconnect-python
rsconnect add --account YOUR_ACCOUNT --name YOUR_NAME --token YOUR_TOKEN --secret YOUR_SECRET
rsconnect deploy shiny . --name YOUR_NAME --title project4-readmission-dashboard
```

Put all three files in the same folder before deploying.
