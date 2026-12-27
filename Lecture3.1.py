from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage,SystemMessage,ToolMessage
from langsmith import traceable
MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"

# ---- Define langchain tools ------
@tool
def get_product_price(product : str) -> float: 
    """Lookup for the price of product in the catalog"""
    print(f"Executing >>> to get details for {product}")
    prices = {"laptop":231.34,"keyboard":189.34,"headphones":876.12}
    return prices.get(product,0)

@tool
def apply_discount(price: float , discount_tier:str) -> float:
    """Apply discount to price and return final value 
    Available tiers: bronze, silver, gold"""
    print(f"Applying discount tier : {discount_tier} to price {price}")
    discount_percent = {"bronze":5 , "silver":12 , "gold":23}
    discount = discount_percent.get(discount_tier,0)
    return round(price * (1-discount/100),2)

@traceable(name="langchain agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    llm = init_chat_model(f"ollama:{MODEL}",temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    message = [
        SystemMessage (
            content="You are here for shopping assistant." 
            "You have access to product catalog"
            "and discuss a catalog tool \n\n"
            "STRICT RULES - you must follow these rules exactly: \n"
            "1. Never guess or assume any product price"
            "You must get_product_price first to get the price"
            "2.Only apply discount after you have recieved a price from get_product_price. Pass the exact price returned by get_product_price.\n"
            "3.Never calculate discount using math. Always use apply_discount tool.\n"
            "4.If user did not specify discount tier ask them which tier to use - do not assume. \n"
        ),
        HumanMessage(content=question),
    ]
    for iterations in range(1,MAX_ITERATIONS+1):
        print(f"--Iteration: {iterations} --")
        ai_message = llm_with_tools.invoke(message)
        tool_calls = ai_message.tool_calls
        if not tool_calls:
            print(f"\nFinal Ans : {ai_message.content}")
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args",{})
        tool_call_id = tool_call.get("id")
        
        print(f"tool selected : {tool_name} with args : {tool_args}")
        tools_to_use = tools_dict.get(tool_name)
        if tools_to_use is None:
            raise ValueError("No tool found")
        observation = tools_to_use.invoke(tool_args)
        print(f"Tool result : {observation}")   

        message.append(ai_message)
        message.append(ToolMessage(content=str(observation),tool_call_id=tool_call_id))
    print("Maxed out on iterations without an answer")
    return None        

# if __name__ == "__main__":
#     print("Hello langchain agent")
#     print()
#     result = run_agent(question="What is the price of laptop after running gold discount?")
#     print(result)