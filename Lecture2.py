from dotenv import load_dotenv 
from typing import List
from pydantic import BaseModel,Field

load_dotenv()
from langchain.agents import create_agent
# from langchain.tools import tool
from langchain_core.messages import HumanMessage
# from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch


#The point of this class here to represent the source of the ans 
class Source(BaseModel):
    """Scheme for a source used by the agent"""
    url : str  = Field(description="The url of the source ")

#Source pydantic class to be a nested field in other class which is agent_response (have ans and list of sources)
class AgentResponse(BaseModel):
    """Scheme for the agent response  with answer and source"""
    answer:str = Field(description="The agents answer to the query")
    sources:List[Source] = Field(default_factory=list , description="List of sources used to generate answer")

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
tools = [TavilySearch()]
agent  = create_agent(model = llm , tools = tools,response_format=AgentResponse)
#Till now before creating class we got response as string so after we pass
#response_format the answer will be in the form we want .i.e list

def main():
    print("hello from isha jain")
    result = agent.invoke({"messages":[HumanMessage(content="search for 3 job posting for java developer with 2 years of experience in pune .")]})
    print(result)

if __name__ == "__main__":
    main()



### INITIAL PRACTISE FOR TAVILY
# from tavily import TavilyClient
#initializing tavily client
# tavily = TavilyClient()
# @tool # this will convert the python function into a langchain tool

# # langchain will take the metadata of tool name , the description , the argument and going to format
# # it nicely and plug metadata and info into the LLM  
# def search(query:str)->str:
#     """this is the tool that searches over the internet
#       and argument is query and returns a string """
#     print(f"searching for {query}")
#     # return  "Tokyo weather is sunny"
#     return tavily.search(query=query)
###