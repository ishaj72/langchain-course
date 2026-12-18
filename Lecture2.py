from dotenv import load_dotenv 

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient


#initializing tavily client
tavily = TavilyClient()
@tool # this will convert the python function into a langchain tool

# langchain will take the metadata of tool name , the description , the argument and going to format
# it nicely and plug metadata and info into the LLM  
def search(query:str)->str:
    """this is the tool that searches over the internet
      and argument is query and returns a string """
    print(f"searching for {query}")
    # return  "Tokyo weather is sunny"
    return tavily.search(query=query)


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
tools = [search]
agent  = create_agent(model = llm , tools = tools)


def main():
    print("hello from isha jain")
    result = agent.invoke({"messages":[HumanMessage(content="search for 3 job posting for java developer with 2 years of experience in pune .")]})
    print(result)

if __name__ == "__main__":
    main()