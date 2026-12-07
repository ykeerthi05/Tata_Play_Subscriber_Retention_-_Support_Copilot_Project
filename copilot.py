
import json
from pathlib import Path
from typing import Literal
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import mock_llm

from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

from llm_client import call_llm
from features import (build_features,FEATURE_COLUMNS)

from policy_assistant import (
    retrieve,
    format_context,
    build_collection,
    load_policies
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MAX_RETRIES = 2

priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
segments = pd.read_csv(OUTPUT_DIR / "segments.csv")
saved_model = joblib.load(OUTPUT_DIR / "churn_model.joblib")

model = saved_model["model"]
model_threshold = saved_model["threshold"]


# --------------------------------------------------
# 2. PYDANTIC VALIDATION SCHEMA
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal[
        "High", "Medium", "Low"
    ]
    recommended_action: str
    policy_source: str
parser = PydanticOutputParser(pydantic_object=RetentionBrief)


# --------------------------------------------------
# 3. RISK BAND CLASSIFICATION
# --------------------------------------------------

def get_risk_band(probability):
    """Determine the subscriber's retention risk band."""

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 4. RETRIEVE SUBSCRIBER FACTS
# --------------------------------------------------

def get_subscriber_facts(subscriber_id):
    """Retrieve subscriber facts and verify churn probability."""
    subscriber_data = build_features(subscriber_id)

    if len(subscriber_data) != 1:
        raise ValueError(
            f"Expected one subscriber: {subscriber_id}"
        )
    priority_row = priority.loc[priority["subscriber_id"] == subscriber_id]

    if len(priority_row) != 1:
        raise ValueError(
            f"Invalid priority record: {subscriber_id}"
        )
    churn_probability = float(priority_row["churn_probability"].iloc[0])

    # Prepare the same features used in Part B
    X = subscriber_data[FEATURE_COLUMNS].copy()
    X = X.replace({None: np.nan})

    # Re-score using the saved model
    rescored_probability = float(model.predict_proba(X)[0, 1])

    # Verify probability consistency
    assert (
        round(churn_probability, 4)
        == round(rescored_probability, 4)
    ), (
        f"Probability mismatch for {subscriber_id}: "
        f"Saved={churn_probability:.8f}, "
        f"Rescored={rescored_probability:.8f}"
    )

    # Retrieve segment from Part C
    segment_row = segments.loc[segments["subscriber_id"] == subscriber_id]

    if len(segment_row) != 1:
        raise ValueError(
            f"Invalid segment record: {subscriber_id}"
        )

    row = subscriber_data.iloc[0]

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": churn_probability,
        "rescored_probability": rescored_probability,
        "risk_band": get_risk_band(
            churn_probability),
        "tenure_months": int(row["tenure_months"]),
        "n_failed_6m": int(row["n_failed_6m"]),
        "segment": str(segment_row["segment_name"].iloc[0])
    }

    return facts


# --------------------------------------------------
# 5. RETENTION POLICY RULES
# --------------------------------------------------

def expected_action(
    risk_band,
    tenure_months,
    n_failed
):
    """Determine the policy-compliant retention action."""

    if risk_band == "High" and n_failed >= 3:

        return (
            "Offer an auto-renew setup call "
            "and a 7 day grace extension."
        )

    elif risk_band == "High" and tenure_months >= 12:

        return (
            "Offer a loyalty discount of 15 percent "
            "on the next three recharges."
        )

    elif risk_band == "High":

        return (
            "Offer a free add-on pack for 2 months."
        )

    return (
        "No retention offer applies; "
        "keep monitoring the account."
    )


# --------------------------------------------------
# 6. SYSTEM PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
RETENTION BRIEF

You are a Tata Play retention assistant.

Generate a personalized retention recommendation
using only the supplied policy context.

Return one JSON object only.

Include the following fields:

- subscriber_id
- risk_band
- recommended_action
- policy_source

Do not invent policies or offers.
""".strip()


# --------------------------------------------------
# 7. BUILD USER MESSAGE
# --------------------------------------------------

def build_user_message(facts, chunks):
    """Format subscriber facts and retrieved policy context."""

    context = format_context(chunks)

    return (
        "FACTS:\n"

        f"subscriber_id: "
        f"{facts['subscriber_id']}\n"

        f"risk_band: "
        f"{facts['risk_band']}\n"

        f"tenure_months: "
        f"{int(facts['tenure_months'])}\n"

        f"failed_recharges_6m: "
        f"{int(facts['n_failed_6m'])}\n"

        f"segment: "
        f"{facts['segment']}\n\n"

        f"POLICY CONTEXT:\n{context}"
    )


# --------------------------------------------------
# 8. VALIDATE RETENTION BRIEF
# --------------------------------------------------

def validate_brief(brief, facts, chunks):
    """Validate generated facts and policy compliance."""

    if brief.subscriber_id != facts["subscriber_id"]:

        raise ValueError(
            "Subscriber ID mismatch"
        )

    if brief.risk_band != facts["risk_band"]:

        raise ValueError(
            "Risk band mismatch"
        )

    if brief.policy_source not in load_policies():

        raise ValueError(
            "Invalid policy source"
        )

    retrieved_sources = {
        chunk["source"]
        for chunk in chunks
    }

    if brief.policy_source not in retrieved_sources:

        raise ValueError(
            "Policy source was not retrieved"
        )

    if brief.policy_source != "retention_offers_policy.txt":

        raise ValueError(
            "Incorrect retention policy source"
        )

    expected = expected_action(
        facts["risk_band"],
        facts["tenure_months"],
        facts["n_failed_6m"]
    )

    if brief.recommended_action != expected:

        raise ValueError(
            "Recommendation violates retention policy"
        )


# --------------------------------------------------
# 9. GENERATE BRIEF WITH VALIDATION RETRIES
# --------------------------------------------------

def generate_brief(facts, chunks):
    """Generate and validate a brief with up to two retries."""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": build_user_message(
                facts,
                chunks
            )
        }
    ]

    for attempt in range(1, MAX_RETRIES + 2):

        raw_response = call_llm(messages)

        try:

            # Pydantic schema validation
            brief = parser.invoke(raw_response)

            # Business rule validation
            validate_brief(
                brief,
                facts,
                chunks
            )

            return {
                "status": "valid",
                "attempts": attempt,
                "brief": json.loads(
                    brief.model_dump_json()
                )
            }

        except (
            OutputParserException,
            ValueError
        ) as error:

            if attempt <= MAX_RETRIES:

                messages.extend([
                    {
                        "role": "assistant",
                        "content": raw_response
                    },
                    {
                        "role": "user",
                        "content": (
                            "VALIDATION ERROR: "
                            + str(error)
                        )
                    }
                ])

            else:

                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "brief": None,
                    "error": str(error)
                }


# --------------------------------------------------
# 10. BUILD RETENTION BRIEF
# --------------------------------------------------

def build_brief(subscriber_id):
    """Build a complete policy-grounded retention brief."""

    # Retrieve facts from Parts A, B and C
    facts = get_subscriber_facts(
        subscriber_id
    )

    # Construct semantic retrieval query
    query = (
        f"retention offer for a "
        f"{facts['risk_band']} risk subscriber with "
        f"{facts['tenure_months']} months tenure and "
        f"{facts['n_failed_6m']} failed recharges"
    )

    # Retrieve top three policy chunks
    chunks = retrieve(
        query,
        k=3
    )

    # Generate and validate the recommendation
    result = generate_brief(
        facts,
        chunks
    )

    return {
        "facts": facts,
        **result
    }


# --------------------------------------------------
# 11. MAIN EXECUTION
# --------------------------------------------------

def main():
    """Generate retention briefs for all priority subscribers."""

    # Build the original D4 vector collection
    build_collection(
        size=400,
        overlap=60
    )

    mock_llm.reset()

    results = []

    risk_counts = Counter()
    action_counts = Counter()
    source_counts = Counter()

    print("\nRETENTION COPILOT")
    print("=" * 60)

    print(
        "Priority subscribers:",
        len(priority)
    )

    print(
        "Saved model:",
        type(model.named_steps["model"]).__name__
    )

    print(
        "Model threshold:",
        model_threshold
    )

    for subscriber_id in priority["subscriber_id"]:

        result = build_brief(
            subscriber_id
        )

        results.append(result)

        facts = result["facts"]

        risk_counts[
            facts["risk_band"]
        ] += 1

        print("\n" + "-" * 60)

        print(
            "Subscriber:",
            subscriber_id
        )

        print(
            "Saved probability:",
            round(facts["churn_probability"], 6)
        )

        print(
            "Rescored probability:",
            round(facts["rescored_probability"], 6)
        )

        print(
            "Risk band:",
            facts["risk_band"]
        )

        print(
            "Tenure:",
            facts["tenure_months"]
        )

        print(
            "Failed recharges:",
            facts["n_failed_6m"]
        )

        print(
            "Segment:",
            facts["segment"]
        )

        print(
            "Status:",
            result["status"]
        )

        if result["status"] == "valid":

            brief = result["brief"]

            action_counts[
                brief["recommended_action"]
            ] += 1

            source_counts[
                brief["policy_source"]
            ] += 1

            print(
                "Recommendation:",
                brief["recommended_action"]
            )

            print(
                "Policy source:",
                brief["policy_source"]
            )

        else:

            print(
                "Validation error:",
                result.get("error")
            )

    # --------------------------------------------------
    # 12. SAVE OUTPUT
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    output_file = (OUTPUT_DIR / "retention_briefs.jsonl")

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:
        for result in results:
            file.write(
                json.dumps(result) + "\n"
            )

    # --------------------------------------------------
    # 13. EVALUATION SUMMARY
    # --------------------------------------------------

    valid_count = sum(
        result["status"] == "valid"
        for result in results
    )
    manual_review_count = (len(results) - valid_count)

    total_attempts = sum(
        result["attempts"]
        for result in results
    )

    total_calls = mock_llm._state["calls"]

    print("\nRETENTION BRIEF SUMMARY")
    print("=" * 60)
    print("Total subscribers:",len(results))
    print("Probability consistency checks:", len(results))
    print("Valid briefs:", valid_count)
    print("Manual review:", manual_review_count)

    print("\nRISK BAND COUNTS")

    for band in ["High", "Medium", "Low"]:

        print(
            band,
            ":",
            risk_counts[band]
        )

    print("\nRECOMMENDED ACTION COUNTS")

    for action, count in action_counts.items():
        print(action, ":", count)
    print("\nPOLICY SOURCE COUNTS")

    for source, count in source_counts.items():
        print(source, ":", count)
    print("\nLogical LLM attempts:", total_attempts)
    print("Recovered rate limits:", total_calls - total_attempts)
    print("Total API calls:", total_calls)
    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
