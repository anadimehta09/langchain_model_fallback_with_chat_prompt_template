from langchain_core.prompts import ChatPromptTemplate ,MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage , AIMessage
from dotenv import load_dotenv

load_dotenv()

chatgpt = ChatOpenAI(model="gpt-5")
gemini = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

model = chatgpt.with_fallbacks([gemini])

system_prompt = input("enter the system prompt: ")

chat_history =[]

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human","{user_input}")

])

chain = prompt|model

while True:
    user_input= input("You: ")
    if user_input =="exit":
        break
    result = chain.invoke({
        "user_input":user_input,
        "chat_history":chat_history
    })
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(result)
    print(result.content)
