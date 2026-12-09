from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
import os

load_dotenv() # will look for dotenv file and load env variable into local env

def main():
    print("Hello from langchain-course!")   
    print(os.environ.get("GOOGLE_API_KEY"))
    information = """
    As the co-founder and CEO of Tesla, Elon leads all product design, engineering and global manufacturing of the company's electric vehicles, battery products and solar energy products.
    Tesla’s mission is to build a world of amazing abundance. The first Tesla product, the Roadster sports car, debuted in 2008, followed by the Model S sedan, which was introduced in 2012, and the Model X SUV, which launched in 2015. Model S received Consumer Reports’ Best Overall Car and has been named the Ultimate Car of the Year by Motor Trend, while Model X was the first SUV ever to earn 5-star safety ratings in every category and sub-category in the National Highway Traffic Safety Administration’s tests. In 2017, Tesla began deliveries of Model 3, a mass-market electric vehicle with more than 320 miles of range, and unveiled Tesla Semi, which is designed to save owners at least $200,000 over a million miles based on fuel costs alone. In 2019, Tesla unveiled Cybertruck, which will have better utility than a traditional truck and more performance than a sports car, as well as the Model Y compact SUV, which began customer deliveries in early 2020.
    """

    summary_template = """
    given the information {information} about the person i want you to create:
    1. A short summary
    2. Two interesting facts about them
    """
    # why not use f "{information}" -> this is because prompt template is going to enforce that we supply exact variable we expect and i we get input
    # or we mispell it we dont get broken prompt. Gives reusablity and more clarity since it can be used in other langchain. 
    # THIS IS FIRST CLSS CITIZEN -> GOING TO GET LOCKED,GET TRACED
    summary_prompt_template = PromptTemplate(input_variable=["information"],template=summary_template)

    #temprature - it handles how random or creative vs tricked and deterministic the model response is going to be 
    # llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")#temperature=0,) 
    llm = ChatOllama(temperature = 0 , model = "gemma3:270m")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information":information})
    print(response.content)

    
if __name__ == "__main__":
    main()
