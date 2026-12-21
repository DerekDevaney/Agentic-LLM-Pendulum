from openai import OpenAI

client = OpenAI(
    base_url = "http://localhost:11434/v1",
    api_key = "ollama"
)
MODEL_NAME = "qwen2.5-coder:7b"

system_prompt = """
Put your system prompt in between the triple quotes.
It can even be multiple lines!
"""

user_prompt = """
Do the same thing with your user_prompt.
It can also be multiple lines!
"""

response = client.chat.completions.create(
    model = MODEL_NAME,
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ],
    temperature = 1.0
)

output = response.choices[0].message.content
print(output)