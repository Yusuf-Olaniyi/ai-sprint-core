import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # reads .env and puts GROQ_API_KEY into the environment

api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY is missing. Add it to .env in the project root.")

client = Groq(api_key=api_key)

MODEL = "qwen/qwen3.8-27b" # copy one from the Groq console's Models page

start = time.perf_counter()
resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "In one sentence, what is an embedding?"}],
    temperature=0,
)
elapsed = time.perf_counter() - start

print("reply:  ", resp.choices[0].message.content)
print("tokens: ", resp.usage.prompt_tokens, "in /", resp.usage.completion_tokens, "out")
print(f"latency: {elapsed:.2f}s")