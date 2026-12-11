"""What a traveler reads when a run cannot produce a plan: the cause in plain words, then a next step.

Error codes stay in logs, traces and the stored failure code; the page gets these sentences.
They are written by code, not a model, because they state limits and spending facts exactly.
"""
from services.common.contracts import ConfirmedTripRequest, ToolEnvelope

LIMIT_MESSAGES = {
    "RUN_LIMIT": "This trip needed more live searches than one plan allows (8), so I stopped before using more. "
                 "Fixed dates, or a shorter date range, need fewer searches.",
    "RUN_TOKEN_LIMIT": "This trip used up the work one plan is allowed, so I stopped. Please try again with fixed dates.",
    "DAILY_CALL_LIMIT": "Today's live searches are used up. You can still plan with recorded prices now, "
                        "or try live prices again tomorrow.",
    "DAILY_SPEND_LIMIT": "Today's live searches are used up. You can still plan with recorded prices now, "
                         "or try live prices again tomorrow.",
}
PAUSED = "Live prices are paused right now, so no live search was made. You can still plan with recorded prices."
INTERRUPTED = "The service restarted while planning this trip, so no plan was made. Please start the trip again."
FAILED = "Something went wrong on our side, and no plan was made. Please try again in a minute."


def stopped_message(request: ConfirmedTripRequest, envelopes: list[ToolEnvelope]) -> str:
    """One plain sentence or two for a run that found nothing usable, most actionable cause first."""
    codes = {envelope.error_code for envelope in envelopes}
    warnings = " ".join(warning for envelope in envelopes for warning in envelope.warnings)
    places = " or ".join(dict.fromkeys(request.destinations))
    if "PROVIDER_LIMIT_REACHED" in codes:
        return next((text for reason, text in LIMIT_MESSAGES.items() if f"({reason})" in warnings), PAUSED)
    if "PROVIDER_NO_RESULTS" in codes:
        return (f"I couldn't find both flights and hotels from {request.origin} to {places} for the dates I checked, "
                "so no plan was made. Nearby dates or another airport may work.")
    if "FIXTURE_NOT_AVAILABLE" in codes:
        return ("Recorded prices cover only a few sample trips, and this isn't one of them. Turn on live prices "
                "with your access code, or try a sample trip such as SFO to Seattle or Portland.")
    if "PROVIDER_CURRENCY_MISMATCH" in codes:
        return "The provider returned prices in another currency, so I didn't use them. No plan was made."
    if "PROVIDER_ERROR" in codes:
        return "The flight and hotel search didn't respond just now, so no plan was made. Please try again in a minute."
    return (f"I couldn't put together a complete flight and hotel option from {request.origin} to {places}, "
            "so no plan was made. Other dates or a nearby airport may work.")
