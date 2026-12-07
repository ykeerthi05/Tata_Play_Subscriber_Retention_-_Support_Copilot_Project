import json
from pathlib import Path
from typing import Optional, Literal
from collections import Counter

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompt_values import ChatPromptValue

from ticket_classifier import invoke_llm

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"

MAX_RETRIES = 2

class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool

def demonstrate_validation():
    """Demonstrate Pydantic coercion and validation errors."""

    base_record = {
        "subscriber_id": "TP00001",
        "category": "billing",
        "urgency": 3,
        "wants_refund": True
    }

    test_cases = {
        "String urgency": {
            **base_record,
            "urgency": "3"
        },
        "Invalid urgency": {
            **base_record,
            "urgency": 9
        },
        "Invalid category": {
            **base_record,
            "category": "refund"
        }
    }

    for name, data in test_cases.items():

        print(f"\n{name}")

        try:
            record = TicketRecord(**data)

            print("Valid record:", record)
            print("Urgency:", record.urgency)
            print("Type:", type(record.urgency).__name__)

        except ValidationError as error:

            for detail in error.errors():
                print("Field:", detail["loc"][0])
                print("Error type:", detail["type"])

parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

SYSTEM_PROMPT = """
TICKET EXTRACTOR

You are a Tata Play customer support assistant.

Extract structured information from the customer ticket.

Identify:
- Subscriber ID, or null if unavailable.
- Category of the ticket.
- Urgency between 1 and 5.
- Whether the customer wants a refund.

Return one valid JSON object.

{format_instructions}
""".strip()


def build_prompt():
    """Build the extraction prompt with schema instructions."""

    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{ticket}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )


prompt = build_prompt()

chain = prompt | invoke_llm | parser

def identify_failure(raw_response, ticket):
    """Identify JSON parsing and schema validation failures."""

    try:
        data = json.loads(raw_response)

    except json.JSONDecodeError:

        if ticket.strip() in ("", "..."):
            return "unreadable_ticket"

        return "invalid_json_chatty"

    try:
        TicketRecord.model_validate(data)

    except ValidationError as error:

        fields = {
            detail["loc"][0]
            for detail in error.errors()
        }

        if "urgency" in fields:
            return "invalid_urgency"

        if "category" in fields:
            return "invalid_category"

        return "other_schema_error"

    return "other_parser_error"


def extract_ticket(ticket, failure_counts):
    """Extract one ticket, retrying parser/schema failures up to MAX_RETRIES."""

    formatted_messages = prompt.invoke({"ticket": ticket}).to_messages()
    attempts = 0

    for attempt in range(MAX_RETRIES + 1):
        attempts = attempt + 1

        raw_response = invoke_llm(
            ChatPromptValue(messages=formatted_messages)
        )

        try:
            record = parser.parse(raw_response)

            return {
                "status": "valid",
                "record": record.model_dump(),
                "attempts": attempts
            }

        except (OutputParserException, ValidationError) as error:
            failure_type = identify_failure(raw_response, ticket)

            if attempt == 0:
                failure_counts[failure_type] += 1

            if attempt < MAX_RETRIES:
                formatted_messages.append(
                    HumanMessage(
                        content=(
                            "VALIDATION ERROR: "
                            f"{failure_type}. Please return valid JSON matching "
                            "the required schema."
                        )
                    )
                )
                continue

    return {
        "status": "manual_review",
        "record": None,
        "attempts": attempts,
        "raw_response": raw_response
    }


def main():
    """Process all tickets and report extraction results."""

    demonstrate_validation()

    tickets = pd.read_csv(DATA_DIR / "tickets.csv")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mock_llm.reset()

    failure_counts = Counter()
    results = []

    for row in tickets.itertuples(index=False):

        result = extract_ticket(
            row.text,
            failure_counts
        )

        results.append({
            "ticket_id": row.ticket_id,
            **result
        })

    output_file = OUTPUT_DIR / "ticket_extractions.jsonl"

    with open(output_file, "w", encoding="utf-8") as file:

        for result in results:
            file.write(json.dumps(result) + "\n")

    valid_records = [
        result for result in results
        if result["status"] == "valid"
    ]

    first_attempt = sum(
        result["attempts"] == 1
        for result in valid_records
    )

    after_one_retry = sum(
        result["attempts"] == 2
        for result in valid_records
    )

    after_two_retries = sum(
        result["attempts"] == 3
        for result in valid_records
    )

    manual_review = sum(
        result["status"] == "manual_review"
        for result in results
    )

    refund_count = sum(
        result["record"]["wants_refund"]
        for result in valid_records
    )

    null_subscriber_count = sum(
        result["record"]["subscriber_id"] is None
        for result in valid_records
    )

    total_attempts = sum(
        result["attempts"]
        for result in results
    )

    total_calls = mock_llm._state["calls"]

    recovered_rate_limits = total_calls - total_attempts

    print("\nEXTRACTION SUMMARY")
    print("=" * 50)

    print("Total tickets:", len(tickets))
    print("Valid records:", len(valid_records))
    print("Valid on first attempt:", first_attempt)
    print("Valid after one retry:", after_one_retry)
    print("Valid after two retries:", after_two_retries)
    print("Manual review:", manual_review)

    print("\nFIRST ATTEMPT FAILURES")
    print("=" * 50)

    for failure_type, count in failure_counts.items():
        print(f"{failure_type}: {count}")

    print("Total first attempt failures:",
          sum(failure_counts.values()))

    print("\nADDITIONAL METRICS")
    print("=" * 50)

    print("Wants refund:", refund_count)
    print("Null subscriber IDs:", null_subscriber_count)
    print("Total extraction attempts:", total_attempts)
    print("Recovered rate limits:", recovered_rate_limits)
    print("Total API calls:", total_calls)

    print("\nMANUAL REVIEW TICKETS")

    for result in results:
        if result["status"] == "manual_review":
            print(result["ticket_id"])

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()