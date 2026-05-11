from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model

model = init_chat_model("gpt-5.4-nano")

response = model.invoke("What is ML?")

print(response.content)
