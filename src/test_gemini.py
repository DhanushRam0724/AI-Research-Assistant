import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

models = client.models.list()

print("Available generation models:")

for model in models:
    if "generateContent" in (model.supported_actions or []):
        print(model.name)