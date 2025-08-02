import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner,WebSearchTool, function_tool, set_tracing_disabled
import logfire
import requests
from newspaper import Article

logfire.configure()
logfire.instrument_openai_agents()

# Load environment variables
load_dotenv()

BASE_URL = os.getenv("BASE_URL") 
API_KEY = os.getenv("API_KEY") 
MODEL_NAME = os.getenv("MODEL_NAME") 

if not BASE_URL or not API_KEY or not MODEL_NAME:
    raise ValueError(
        "Please set BASE_URL, API_KEY, and MODEL_NAME."
    )
GNEWS_API_KEY = "f543d135d5e42db0f479b802a613480f"    

client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
set_tracing_disabled(disabled=True)



def fetch_full_article(url: str) -> str:
    try:
        article = Article(url)
        article.download()
        article.parse()
        # print(article.text[:500] )
        return article.text[:400]  # Limit to 1500 characters to keep response size reasonable
        
    except Exception as e:
        return f"Failed to fetch article: {e}"

@function_tool
def get_news(topic: str) -> str:
    """Get top 3 news details for topics on sports, tech and politics."""
    url = f"https://gnews.io/api/v4/search?q={topic}&token={GNEWS_API_KEY}&lang=en&max=3"
    response = requests.get(url)
    if response.status_code != 200:
        return f"Error fetching news: {response.status_code}"
    
    articles = response.json().get("articles", [])
    if not articles:
        return f"No news found for '{topic}'."

    result = []
    news_details = []
    for article in articles:
        full_text=fetch_full_article(article['url'])
        result.append(f"📰 {article['title']}\n🔗 {article['url']}")
        print("full text:---",full_text)
        news_details.append(full_text)
    print(f"news details: {news_details}")

    # Return or print final joined result
    ouput = "\n\n---\n\n".join(news_details)
    print(f"news details: {ouput[:1000]}...")  # Prevent overload in logs
    return ouput
    

agent = Agent(
    name="Assistant", 
    instructions="You are a helpful news assistant and provide details news on sports, tech and politics ",
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[get_news]
)

def main():
    result = Runner.run_sync(agent, "What's happening in the sports world now?")
    print(result.final_output)

if __name__ == "__main__":
    main()