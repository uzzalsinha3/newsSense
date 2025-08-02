import os
import asyncio
import warnings
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner,WebSearchTool, function_tool, set_tracing_disabled
import logfire
import requests
from newspaper import Article
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.docstore.document import Document
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOpenAI  # Note: import from langchain_community

logfire.configure()
logfire.instrument_openai_agents()

# Load environment variables
load_dotenv()

BASE_URL = os.getenv("BASE_URL") 
API_KEY = os.getenv("API_KEY") 
MODEL_NAME = os.getenv("MODEL_NAME") 
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

if not BASE_URL or not API_KEY or not MODEL_NAME:
    raise ValueError(
        "Please set BASE_URL, API_KEY, and MODEL_NAME."
    )
GNEWS_API_KEY = "f543d135d5e42db0f479b802a613480f"    

client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
set_tracing_disabled(disabled=True)

warnings.filterwarnings("ignore", category=FutureWarning)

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
    return f"{ouput}\n\nPlease store this news data into the vector database."

    

@function_tool
async def embed_and_store_news(texts: str) -> str:
    """
    Given combined news text, embed and store in FAISS vectorstore asynchronously.
    Returns confirmation message.
    """
    documents = [Document(page_content=txt) for txt in texts.split("\n\n---\n\n") if txt.strip()]
    if not documents:
        return "No valid news documents to embed."

    # embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = FAISS.from_documents(documents, embedding_model)
    vectorstore.save_local("faiss_news_db")
    print(f"uzzal={len(documents)}")
    print("[DB_AGENT] Embedding and storing news...")

    return f"Embedded and stored {len(documents)} news articles in FAISS."


db_agent = Agent(
    name="Database Specialist",
    handoff_description="Specialist agent for storing news into database",
    instructions="""
    You are a database specialist and you will store the news in the vector database.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[embed_and_store_news],
    # output_type=HotelRecommendation
)


agent = Agent(
    name="Assistant", 
    instructions="""
    You are a helpful news assistant and provide detailed news on sports, tech and politics. 
    After providing news, you must ensure that the news is embedded and stored in the vector database, 
    which only the database specialist can do.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[get_news],  # Only `get_news`, so embedding tool is not here
    handoffs=[db_agent],
)

# agent = Agent(
#     name="Assistant", 
#     instructions="You are a helpful news assistant and provide details news on sports, tech and politics. Finally you will store the news on the vector database. ",
#     model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
#     tools=[get_news],
#     handoffs=[db_agent],
# )

# def main():
#     result = Runner.run_sync(agent, "What's happening in the sports world now?")
#     print(result.final_output)

# if __name__ == "__main__":
#     main()

async def main():
    # Example queries to test the system
    queries = [
          "What's happening in the tech world now?",
        # "I want to visit Tokyo for a week with a budget of $3000. What activities do you recommend?"
    ]
    
    for query in queries:
        print("\n" + "="*50)
        print(f"QUERY: {query}")
        
        result = await Runner.run(agent, query)
        
        print("\nFINAL RESPONSE:")
        print(result.final_output) 

if __name__ == "__main__":
    asyncio.run(main())