from groq import Groq
from app.config import GROQ_API_KEY, GROQ_MODEL

# Create a connection to Groq
client = Groq(api_key=GROQ_API_KEY)

# Send a message to the AI model
response = client.chat.completions.create(
    model=GROQ_MODEL,
    messages=[
        {
            "role": "user",
            "content": "Hello! Explain what AI."
        }
    ]
)

# Print the AI response
print(response.choices[0].message.content)