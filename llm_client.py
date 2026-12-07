import os
import requests
import mock_llm
import time

BASE_DELAY = 0.05
MAX_RETRIES = 3

def call_llm(message, temperature=0.0, max_tokens = 300):
    """Call the LLM API with retry and error handling."""
    mode = os.getenv("LLM_MODE", "mock")

    if mode == 'live':
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError('OPENROUTER_API_KEY is not authorized')
        url = os.getenv("LLM_URL", mock_llm.URL)
        post = requests.post
    else:
        api_key = "offline-mock"
        url = mock_llm.URL
        post = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": message,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(MAX_RETRIES + 1):

        response = post(
            url,
            headers=headers,
            json=payload
        )
        if response.status_code == 200:
            choice = response.json()["choices"][0]

            if choice["finish_reason"] == "length":
                print("Warning: Response truncated due to token limit")

            return choice["message"]["content"]

        elif response.status_code == 429:

            if attempt == MAX_RETRIES:
                raise RuntimeError("Maximum retries exceeded")

            delay = BASE_DELAY * (2 ** attempt)

            print(f"Rate limited. Retrying in {delay} seconds")

            time.sleep(delay)

        else:
            raise RuntimeError(
                f"API Error {response.status_code}: {response.text}"
            )

    
    