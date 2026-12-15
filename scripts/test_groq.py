from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq()

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": "In one sentence, explain what Retrieval-Augmented Generation (RAG) is."
        }
    ],
    temperature=0.2,
)

print(response.choices[0].message.content)