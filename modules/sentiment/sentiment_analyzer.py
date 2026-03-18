import os
import pandas as pd
from datetime import datetime, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from config.settings import Settings
import logging

SENTIMENT_PATH = os.path.join(Settings.DATA_DIR, "sentiment_cache.parquet")

def get_news_sentiment(ib, query=Settings.NEWS_QUERY, days=7):
    """
    Fetch news sentiment from IBKR feed – returns 0.0 if fails.
    """
    end = datetime.now()
    start = end - timedelta(days=days)

    try:
        news = ib.reqNewsBulletins(allMessages=True)
        if news is None:
            logging.warning("IBKR news bulletins returned None")
            return 0.0
        articles = [n.body for n in news if n.body and any(q.lower() in n.body.lower() for q in query.split(" OR "))]
    except Exception as e:  # ← Changed: no APIError here
        logging.error(f"News fetch failed: {e}")
        return 0.0

    if not articles:
        logging.info("No relevant articles found.")
        return 0.0

    analyzer = SentimentIntensityAnalyzer()
    scores = [analyzer.polarity_scores(text)['compound'] for text in articles]

    if not scores:
        return 0.0

    return pd.Series(scores).mean()