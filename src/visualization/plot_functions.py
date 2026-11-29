"""Charts for the social-media sentiment command-line analysis."""
from pathlib import Path

import matplotlib.pyplot as plt
from wordcloud import WordCloud


def save(ax, directory, filename, title, ylabel=None):
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.figure.tight_layout()
    ax.figure.savefig(Path(directory) / filename)
    plt.close(ax.figure)


def plot_sentiment_distribution(df, directory):
    counts = df["computed_sentiment"].value_counts()
    save(counts.plot.bar(), directory, "sentiment_distribution.png", "Predicted sentiment", "Posts")


def plot_sentiment_trend(df, directory):
    daily = df.groupby(df["Timestamp"].dt.normalize())["sentiment_score"].mean()
    save(daily.plot(), directory, "sentiment_trends.png", "Daily mean sentiment polarity", "Polarity")


def plot_top_sentiment_engagement(df, directory):
    engagement = df.assign(engagement=df["Likes"] + df["Retweets"])
    averages = engagement.groupby("computed_sentiment")["engagement"].mean()
    save(averages.plot.bar(), directory, "sentiment_engagement.png", "Mean engagement by sentiment",
         "Likes and retweets per post")


def plot_sentiment_by_platform(df, directory):
    counts = df.groupby(["Platform", "computed_sentiment"]).size().unstack(fill_value=0)
    save(counts.plot.bar(stacked=True), directory, "sentiment_by_platform.png", "Sentiment by platform", "Posts")


def plot_top_hashtags(df, directory):
    tags = df["Hashtags"].dropna().str.findall(r"#([^\s#]+)").explode().dropna()
    fig, ax = plt.subplots()
    if not tags.empty:
        tags.value_counts().head(10).sort_values().plot.barh(ax=ax)
    save(ax, directory, "top_hashtags.png", "Most frequent hashtags")


def plot_activity_by_hour(df, directory):
    counts = df["Hour"].value_counts().reindex(range(24), fill_value=0)
    save(counts.plot.bar(), directory, "activity_by_hour.png", "Posting activity by hour", "Posts")


def plot_sentiment_by_country(df, directory):
    top = df["Country"].value_counts().head(8).index
    counts = df[df["Country"].isin(top)].groupby(["Country", "computed_sentiment"]).size()
    save(counts.unstack(fill_value=0).plot.bar(stacked=True), directory, "sentiment_by_country.png",
         "Sentiment in the eight countries with the most posts", "Posts")


def generate_wordcloud(df, directory):
    text = " ".join(df["processed_text"].dropna()).strip()
    if text:
        cloud = WordCloud(width=900, height=450, background_color="white", random_state=42)
        cloud.generate(text).to_file(str(Path(directory) / "wordcloud.png"))
