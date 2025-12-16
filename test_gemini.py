import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure the API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("Error: GEMINI_API_KEY not found in .env file")
    exit(1)

genai.configure(api_key=GEMINI_API_KEY)

# List available models
print("Available models:")
for model in genai.list_models():
    if 'generateContent' in model.supported_generation_methods:
        print(f"- {model.name} (supports generateContent)")

# Test generating content
try:
    print("\nTesting model generation...")
    model = genai.GenerativeModel('gemini-pro')
    response = model.generate_content("What is 2+2?")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"Error: {e}")
    print("\nTroubleshooting steps:")
    print("1. Make sure you have a valid API key in your .env file")
    print("2. Check your internet connection")
    print("3. Try updating the google-generativeai package: pip install --upgrade google-generativeai")
    print("4. Check the Gemini API status page for any outages")
