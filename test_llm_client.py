
import mock_llm
from llm_client import call_llm


def run_demo():
    """Demonstrate authentication, token limits, memory and retries."""

    messages = [
        {"role": "user", "content": "Hello"}
    ]

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 300
    }

    headers = {
        "Authorization": "Bearer offline-mock",
        "Content-Type": "application/json"
    }

    # Test 1: Missing authorization
    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers={},
        json=payload
    )

    print("Missing authorization:", response.status_code)

    # Test 2: Wrong URL
    mock_llm.reset()

    response = mock_llm.post(
        "https://wrong-url.com",
        headers=headers,
        json=payload
    )

    print("Wrong URL:", response.status_code)

    # Test 3: Token limit
    mock_llm.reset()

    short_payload = {**payload, "max_tokens": 3}

    response = mock_llm.post(
        mock_llm.URL,
        headers=headers,
        json=short_payload
    )

    print(
        "Finish reason:",
        response.json()["choices"][0]["finish_reason"]
    )

    # Test 4: Without conversation history
    mock_llm.reset()

    print(call_llm([
        {"role": "user", "content": "What is my name?"}
    ]))

    # Test 5: With conversation history
    mock_llm.reset()

    print(call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Hello Asha!"},
        {"role": "user", "content": "What is my name?"}
    ]))

    # Test 6: Rate limit and retry
    mock_llm.reset()

    for i in range(30):
        call_llm(messages)

    total_calls = mock_llm._state["calls"]

    print("Successful requests:", 30)
    print("Total API calls:", total_calls)
    print("Recovered rate limits:", total_calls - 30)


if __name__ == "__main__":
    run_demo()
