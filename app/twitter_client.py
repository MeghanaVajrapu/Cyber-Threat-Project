import os
import tweepy  # type: ignore
from dotenv import load_dotenv  # type: ignore

# Load environment variables from .env file
load_dotenv()

# Twitter API credentials
BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN")
CONSUMER_KEY = os.getenv("TWITTER_CONSUMER_KEY")
CONSUMER_SECRET = os.getenv("TWITTER_CONSUMER_SECRET")
ACCESS_TOKEN = os.getenv("TWITTER_ACCESS_TOKEN")
ACCESS_TOKEN_SECRET = os.getenv("TWITTER_ACCESS_TOKEN_SECRET")

class TwitterThreatClient:
    def __init__(self):
        """Initialize the Twitter client using Tweepy."""
        if not BEARER_TOKEN:
            print("Warning: TWITTER_BEARER_TOKEN is not set. Twitter API will not work.")
            self.client = None
        else:
            try:
                # Use Tweepy Client for Twitter API v2
                self.client = tweepy.Client(
                    bearer_token=BEARER_TOKEN,
                    consumer_key=CONSUMER_KEY,
                    consumer_secret=CONSUMER_SECRET,
                    access_token=ACCESS_TOKEN,
                    access_token_secret=ACCESS_TOKEN_SECRET,
                    wait_on_rate_limit=True
                )
                print("Twitter API client initialized successfully.")
            except Exception as e:
                print(f"Error initializing Twitter client: {e}")
                self.client = None

    def fetch_threat_tweets(self, query="cyberattack OR ransomware OR malware OR ddos OR phishing", max_results=10):
        """
        Fetch recent tweets based on the given cyber threat query.
        
        Args:
            query (str): The search query. Default looks for common cyber threats.
                         We exclude retweets to get original content.
            max_results (int): Number of tweets to return (10-100 for API v2).
        
        Returns:
            list: A list of strings (tweet text).
        """
        if not self.client:
            return ["Error: Twitter client not initialized. Check your API keys."]

        # Refine query to exclude retweets for better quality data, and ensure English
        search_query = f"{query} -is:retweet lang:en"

        try:
            response = self.client.search_recent_tweets(  # type: ignore
                query=search_query,
                max_results=max_results,
                tweet_fields=['created_at', 'author_id']
            )

            tweets_text = []
            if response.data:
                for tweet in response.data:
                    # Basic cleaning to remove newlines for better display
                    clean_text = tweet.text.replace("\n", " ").strip()
                    tweets_text.append(clean_text)
            
            return tweets_text

        except tweepy.errors.TooManyRequests:
            return ["Rate limit exceeded. Please wait before fetching more tweets."]
        except tweepy.errors.Unauthorized:
            return ["Unauthorized. Check your Twitter API Keys and ensure you have v2 access approved."]
        except tweepy.errors.Forbidden as e:
            return [f"Access forbidden: {str(e)}. Ensure your app is attached to a Project in the Twitter Developer Portal."]
        except Exception as e:
            return [f"An error occurred fetching tweets: {str(e)}"]

if __name__ == "__main__":
    # Test the client
    client = TwitterThreatClient()
    tweets = client.fetch_threat_tweets(max_results=10)
    print("\n--- Recent Cyber Threat Tweets ---")
    for i, t in enumerate(tweets, 1):
        print(f"{i}. {t[:100]}...")
