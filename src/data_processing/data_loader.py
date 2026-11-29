"""Read the social-media export and normalize the fields used by the analysis."""
import pandas as pd


def load_data(path):
    df = pd.read_csv(path)
    columns = {"Text", "Sentiment", "Timestamp", "Platform", "Hashtags",
               "Retweets", "Likes", "Country"}
    missing = sorted(columns - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(missing)}")
    for column in ("Text", "Sentiment", "Platform", "Country", "Hashtags"):
        df[column] = df[column].str.strip()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="raise")
    df["Hour"] = df["Timestamp"].dt.hour
    if df.empty:
        raise ValueError("The dataset contains no posts.")
    return df
