from pathlib import Path

import pandas as pd
import mock_llm
from llm_client import call_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"

LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]

WEAK_PROMPT = "TICKET CLASSIFIER. Classify the ticket."

STRONG_PROMPT = """
TICKET CLASSIFIER.
You are a Tata Play customer support assistant.
Classify the ticket into exactly one of these labels:
billing, signal, plan_change, cancellation.
Return only the label.
Do not create new labels.
""".strip()

def invoke_llm(prompt):
    role_mapping = {
        'system': 'system',
        'human': 'user',
        'ai': 'assistant'
    }

    messages = [
        {
            "role": role_mapping[message.type],
            "content": message.content
        }
        for message in prompt.to_messages()
    ]

    return call_llm(messages)

def build_chain(system_prompt):
    """Build a LangChain classification pipeline."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    return prompt | invoke_llm | StrOutputParser()

def build_few_shot_prompt():
    """Build a classification prompt with labelled examples."""

    few_shot_ex = pd.read_csv(
        DATA_DIR / "few_shot_examples.csv"
    )

    formatted_examples = "\n\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in few_shot_ex.itertuples(index=False)
    )

    return (
        STRONG_PROMPT
        + "\n\nExamples:\n"
        + formatted_examples
    )

def evaluate_prompt(system_prompt, tickets, name):
    """Evaluate classification accuracy and rate limits."""

    mock_llm.reset()

    chain = build_chain(system_prompt)

    predictions = [
        chain.invoke({"ticket": ticket})
        for ticket in tickets["text"]
    ]

    valid_count = sum(prediction in LABELS for prediction in predictions)

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            tickets["true_category"]
        )
    )

    accuracy = correct_count / len(tickets) * 100

    total_calls = mock_llm._state["calls"]
    recovered = total_calls - len(tickets)

    print(f"\n{name}")
    print("-" * 40)
    print(f"Total tickets: {len(tickets)}")
    print(f"Valid labels: {valid_count}")
    print(f"Correct predictions: {correct_count}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Recovered rate limits: {recovered}")
    print(f"Total API calls: {total_calls}")

    return predictions

def main():
    """Run all three classification experiments."""

    tickets = pd.read_csv(DATA_DIR / "tickets.csv")

    # Remove the four unreadable tickets
    tickets = tickets[
        tickets["text"].notna()
        & tickets["text"].str.strip().ne("...")
        & tickets["text"].str.strip().ne("")
    ].copy().reset_index(drop=True)

    print("Readable tickets:", len(tickets))

    # Experiment 1: Weak prompt
    evaluate_prompt(
        WEAK_PROMPT,
        tickets,
        "Weak Prompt"
    )

    # Experiment 2: Strong zero-shot prompt
    tickets["zero_shot"] = evaluate_prompt(
        STRONG_PROMPT,
        tickets,
        "Zero-Shot Prompt"
    )

    # Experiment 3: Few-shot prompt
    tickets["few_shot"] = evaluate_prompt(
        build_few_shot_prompt(),
        tickets,
        "Few-Shot Prompt"
    )

    # Save classification results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_columns = [
        "ticket_id",
        "true_category",
        "zero_shot",
        "few_shot"
    ]

    tickets[output_columns].to_csv(OUTPUT_DIR / "ticket_classification.csv",index=False)

    # Analyse incorrect few-shot predictions
    incorrect = tickets[
        tickets["few_shot"] != tickets["true_category"]
    ]

    print("\nIncorrect Few-Shot Predictions")
    print("=" * 60)

    print(
        incorrect[
            [
                "ticket_id",
                "text",
                "true_category",
                "few_shot"
            ]
        ].to_string(index=False)
    )

    print("\nTotal incorrect:", len(incorrect))

    print("\nSaved: outputs/ticket_classification.csv")


if __name__ == "__main__":
    main()