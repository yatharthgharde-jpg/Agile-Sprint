import pandas as pd
import os

try:
    df = pd.read_csv("data/airflow_issues.csv")
    print(f"Loaded {len(df)} issues for processing.")
    
    # Check if df is empty before grouping
    if df.empty:
        print("Warning: CSV is empty. Check internet or add more issues.")
        exit()

    sprint_data = df.groupby("milestone").agg(
        total_stories=("title","count"),
        completed=("completed","sum"),
        bugs=("bug","sum")
    ).reset_index()

    sprint_data["completion_rate"] = sprint_data["completed"] / sprint_data["total_stories"]

    def actual_result(rate):
        if rate >= 0.8:
            return "Success"
        else:
            return "Failed"

    sprint_data["actual_result"] = sprint_data["completion_rate"].apply(actual_result)

    sprint_data.to_csv("data/sprint_dataset.csv", index=False)

    print("Sprint dataset ready: data/sprint_dataset.csv")

except FileNotFoundError:
    print("Error: Could not find data/airflow_issues.csv. Did you run fetch_airflow_data.py first?")
