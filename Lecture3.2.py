from dotenv import load_dotenv
load_dotenv()
import ollama 
from langsmith import traceable
MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"

# ---- Define langchain tools ------
@traceable(run_type="tool")
def get_product_price(product : str) -> float: 
    """Lookup for the price of product in the catalog"""
    print(f"Executing >>> to get details for {product}")
    prices = {"laptop":231.34,"keyboard":189.34,"headphones":876.12}
    return prices.get(product,0)

@traceable(run_type="tool")
def apply_discount(price: float , discount_tier:str) -> float:
    """Apply discount to price and return final value 
    Available tiers: bronze, silver, gold"""
    print(f"Applying discount tier : {discount_tier} to price {price}")
    discount_percent = {"bronze":5 , "silver":12 , "gold":23}
    discount = discount_percent.get(discount_tier,0)
    return round(price * (1-discount/100),2)

# these are usually auto generated here written is similar to doc
tools_for_llm = [
    {
    "type":"function",
    "function":{
        "name":"get_product_price",
        "description":"Look up to the price of product in catalog",
        "parameters": 
            {
                "type":"object",
                "properties":
                {
                "product":
                    {
                        "type":"string",
                        "description":"The product name, e.g. 'laptop','headphone','keyword'",
                    },
                },
                    "required":["product"]
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier: 'bronze', 'silver', or 'gold'",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]


@traceable(name="OllamaChat",run_type="llm")
def ollama_chat_traced(messages):
    return ollama.chat(model=MODEL,tools=tools_for_llm,messages=messages)

@traceable(name="Ollama agent loop")
def run_agent(question: str):
    tools_dict = {
        "get_product_price" : get_product_price,
        "apply_discount" : apply_discount,
    }
    
    print(f"Question: {question}")
    print("=" * 60)

    message = [
        {
        "role":"system",
            "content":("You are here for shopping assistant." 
            "You have access to product catalog"
            "and discuss a catalog tool \n\n"
            "STRICT RULES - you must follow these rules exactly: \n"
            "1. Never guess or assume any product price"
            "You must get_product_price first to get the price"
            "2.Only apply discount after you have recieved a price from get_product_price. Pass the exact price returned by get_product_price.\n"
            "3.Never calculate discount using math. Always use apply_discount tool.\n"
            "4.If user did not specify discount tier ask them which tier to use - do not assume. \n"
        ),
        },
        {
            "role":"user","content":question
        }

        #In ollama human message is called as user; which conversion is automatically done in init_chat
    ]
    for iterations in range(1,MAX_ITERATIONS+1):
        print(f"--Iteration: {iterations} --")

        response = ollama_chat_traced(messages=message)
        ai_message = response.message
        tool_calls = ai_message.tool_calls
        if not tool_calls:
            print(f"\nFinal Ans : {ai_message.content}")
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.function.name     
        tool_args = tool_call.function.arguments
        
        print(f"tool selected : {tool_name} with args : {tool_args}")
        tools_to_use = tools_dict.get(tool_name)
        if tools_to_use is None:
            raise ValueError("No tool found")
        
        #passing whole dict in place of invoke method 
        observation = tools_to_use(**tool_args)
        print(f"Tool result : {observation}")   

        message.append(ai_message)
        message.append(
            {
                "role":"tool",
                "content":str(observation)
            }
        )
    print("Maxed out on iterations without an answer")
    return None        

if __name__ == "__main__":
    print("Hello langchain agent")
    print()
    result = run_agent(question="What is the price of laptop after running gold discount?")
    print(result)