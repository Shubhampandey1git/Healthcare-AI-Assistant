"""
agent.py
--------
Responsible for:
1. Classifying the user's question into an intent category
2. Routing it to the appropriate tool (RAG pipeline or mock tools)
3. Returning a unified response regardless of which tool was used

Why an agent/router?
- Not every question should go to the RAG pipeline.
- Questions about booking appointments are ACTIONS, not knowledge lookups.
- An agentic workflow lets the system decide the right tool dynamically,
rather than hardcoding a single path for every question.

This is a simple keyword-based router — not a full LLM agent with tool-calling.
That's intentional: it's easier to explain, debug, and demo. In production
you'd use LangChain Agents or LangGraph with proper tool definitions.

Intent categories:
    APPOINTMENT  -> check_available_slots() mock tool
    EMERGENCY    -> immediate safety response, no LLM call needed
    KNOWLEDGE    -> RAG pipeline (default for everything else)
"""

import logging
import random
from datetime import datetime, timedelta

from app.rag import answer_question

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# INTENT DETECTION
# ---------------------------------------------------------------------------

# Keywords that suggest the user wants to book / check / cancel an appointment.
# Keeping this as a simple list makes it easy to extend and easy to explain.
APPOINTMENT_KEYWORDS = [
    "book", "booking", "schedule", "appointment", "slot", "available",
    "availability", "reserve", "cancel appointment", "reschedule",
    "when can i come", "when can i see", "next available"
]

# Keywords that suggest a medical emergency — we short-circuit immediately
# and tell the user to call emergency services without wasting time on RAG.
EMERGENCY_KEYWORDS = [
    "emergency", "chest pain", "can't breathe", "cannot breathe",
    "heart attack", "stroke", "unconscious", "not breathing",
    "severe bleeding", "overdose", "suicidal", "dying"
]

# Departments the mock appointment tool knows about.
# Matches the departments listed in appointment_policy.txt
KNOWN_DEPARTMENTS = [
    "cardiology", "orthopedics", "general medicine", "pediatrics",
    "dermatology", "gynecology", "neurology", "ent", "ophthalmology",
    "psychiatry", "physiotherapy", "dietetics"
]


def detect_intent(question: str) -> str:
    """
    Classify the question into one of three intent categories.

    Uses simple keyword matching — fast, transparent, and easy to explain.
    The order of checks matters: emergency is checked first (safety first),
    then appointment, then everything else defaults to knowledge/RAG.

    Args:
        question: The user's raw question string (will be lowercased internally)

    Returns:
        One of: "emergency", "appointment", "knowledge"
    """
    q = question.lower()

    # Safety first — check for emergency signals before anything else
    if any(keyword in q for keyword in EMERGENCY_KEYWORDS):
        logger.info("Intent detected: EMERGENCY")
        return "emergency"

    # Check for appointment-related intent
    if any(keyword in q for keyword in APPOINTMENT_KEYWORDS):
        logger.info("Intent detected: APPOINTMENT")
        return "appointment"

    # Default: treat as a knowledge question -> route to RAG
    logger.info("Intent detected: KNOWLEDGE")
    return "knowledge"


def extract_department(question: str) -> str:
    """
    Try to extract a department name from the question.

    Scans the question for any known department name.
    If none found, defaults to "General Medicine".

    Args:
        question: The user's raw question string

    Returns:
        Department name string
    """
    q = question.lower()
    for dept in KNOWN_DEPARTMENTS:
        if dept in q:
            return dept.title()  # e.g. "cardiology" -> "Cardiology"
    return "General Medicine"


# ---------------------------------------------------------------------------
# MOCK TOOLS
# ---------------------------------------------------------------------------

def check_available_slots(department: str, days_ahead: int = 7) -> dict:
    """
    Mock tool: simulate checking appointment availability for a department.

    This does NOT connect to a real scheduling system.
    It generates realistic-looking fake slots to demonstrate the agentic
    workflow pattern — tool invocation with structured output.

    In production this would be an API call to the hospital's scheduling system.

    Args:
        department: The clinical department to check (e.g. "Cardiology")
        days_ahead: How many days into the future to generate slots for

    Returns:
        dict with department name and list of available slot strings
    """
    logger.info(f"[MOCK TOOL] check_available_slots called: department={department}")

    # Generate fake but realistic-looking time slots
    slots = []
    today = datetime.now()

    # Simulate 3 available slots spread across the next 7 days
    offsets = sorted(random.sample(range(1, days_ahead + 1), min(3, days_ahead)))
    times = ["9:00 AM", "11:30 AM", "2:00 PM", "3:30 PM", "4:00 PM"]

    for offset in offsets:
        slot_date = today + timedelta(days=offset)
        # Skip Sundays (index 6) — hospital is closed
        if slot_date.weekday() == 6:
            offset += 1
            slot_date = today + timedelta(days=offset)
        slot_time = random.choice(times)
        slots.append(f"{slot_date.strftime('%A, %d %B %Y')} at {slot_time}")

    return {
        "department": department,
        "available_slots": slots,
        "note": "To confirm a booking, please call the scheduling desk or use the patient portal."
    }


def handle_emergency() -> dict:
    """
    Immediate safety response for emergency-sounding questions.

    We skip the LLM entirely — no delay, no chance of an inappropriate response.
    Direct the user to emergency services immediately.

    Returns:
        dict with a hardcoded emergency response
    """
    logger.warning("Emergency intent detected — returning immediate safety response")

    return {
        "answer": (
            "This sounds like it may be a medical emergency. "
            "Please call emergency services immediately (112 in India, 911 in the US) "
            "or go to the nearest Emergency Room right away. "
            "Do not wait for an online response in an emergency situation."
        ),
        "sources": [],
        "confidence": "high",
        "intent": "emergency"
    }


# ---------------------------------------------------------------------------
# MAIN ROUTER
# ---------------------------------------------------------------------------

def run_agent(question: str) -> dict:
    """
    Main entry point for the agentic workflow. Called by POST /ask in main.py.

    Routing logic:
        1. Detect intent from the question
        2. If EMERGENCY  -> return immediate safety response (no LLM)
        3. If APPOINTMENT -> call mock scheduling tool, format response
        4. If KNOWLEDGE  -> run the full RAG pipeline

    This single function is all main.py needs to call — it abstracts away
    which tool was used and always returns the same response shape.

    Args:
        question: The user's raw question string

    Returns:
        dict with keys: answer, sources, confidence, intent
    """
    logger.info(f"Agent received question: '{question}'")

    intent = detect_intent(question)

    # --- Route 1: Emergency ---
    if intent == "emergency":
        response = handle_emergency()
        response["intent"] = "emergency"
        return response

    # --- Route 2: Appointment booking ---
    if intent == "appointment":
        department = extract_department(question)
        slot_data = check_available_slots(department)

        slots_formatted = "\n".join(
            f"  • {slot}" for slot in slot_data["available_slots"]
        )

        answer = (
            f"I can check mock appointment availability for {slot_data['department']}.\n\n"
            f"Available slots:\n{slots_formatted}\n\n"
            f"{slot_data['note']}"
        )

        logger.info(f"Appointment tool returned {len(slot_data['available_slots'])} slots")

        return {
            "answer": answer,
            "sources": [],          # no document sources for a tool call
            "confidence": "high",
            "intent": "appointment"
        }

    # --- Route 3: Knowledge / RAG (default) ---
    result = answer_question(question)
    result["intent"] = "knowledge"
    return result