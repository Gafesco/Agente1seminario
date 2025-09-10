from dotenv import load_dotenv
import os
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Falta GEMINI_API_KEY en .env")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-1.5-flash")
resp = model.generate_content("Di 'Sí, te leo.' si todo está bien.")
print(resp.text)
