import datetime

import anthropic

from pawpal_system import CareTask, Owner, Pet, Priority, Recurrence

# --- Mirror the enum-backed vocabularies from app.py exactly. ---
# These MUST stay in sync with PRIORITY_MAP (app.py:27), CATEGORIES (app.py:28),
# and RECURRENCE_MAP (app.py:32). The enum constraints below are what stop Claude
# from returning a value the mapping dicts can't translate.
PRIORITIES = ["low", "medium", "high"]
CATEGORIES = ["exercise", "feeding", "grooming", "training", "other"]
RECURRENCES = ["One-off", "Daily", "Weekly"]

# The same translation tables app.py uses at app.py:27 and app.py:32, rebuilt
# here from the enums so this module stays self-contained (app.py imports us,
# not the other way around). Keys match the enum values in PRIORITIES /
# RECURRENCES above, so a value that passed the tool's schema always maps.
PRIORITY_MAP = {
    "low": Priority.LOW,
    "medium": Priority.MEDIUM,
    "high": Priority.HIGH,
}
RECURRENCE_MAP = {
    "One-off": Recurrence.NONE,
    "Daily": Recurrence.DAILY,
    "Weekly": Recurrence.WEEKLY,
}

# One Anthropic tool. Its input is a single property, `tasks`, which is an array
# of task objects. Forcing this tool (tool_choice) is what gives us the
# "structured prompting -> structured output" contract.
INTAKE_TOOL = {
    "name": "record_care_tasks",
    "description": (
        "Record the pet care tasks described in the user's message. Extract "
        "every distinct task mentioned and return it as one entry in the "
        "`tasks` array. Only use the provided enum values for priority, "
        "category, and recurrence — never invent new ones. If the user does "
        "not state a field, infer a sensible value from context; leave "
        "`preferred_time` null when no specific time of day is mentioned."
    ),
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "tasks": {
                "type": "array",
                "description": "One entry per care task described by the user.",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": (
                                "Short name of the task, e.g. 'Morning walk' "
                                "or 'Brush coat'."
                            ),
                        },
                        "duration_minutes": {
                            "type": "integer",
                            "description": (
                                "Estimated time to complete the task, in "
                                "whole minutes."
                            ),
                        },
                        "priority": {
                            "type": "string",
                            "enum": PRIORITIES,
                            "description": (
                                "How important the task is. Maps to the "
                                "Priority enum via PRIORITY_MAP."
                            ),
                        },
                        "category": {
                            "type": "string",
                            "enum": CATEGORIES,
                            "description": (
                                "Kind of care activity. Use 'other' when none "
                                "of the specific categories fit."
                            ),
                        },
                        "recurrence": {
                            "type": "string",
                            "enum": RECURRENCES,
                            "description": (
                                "How often the task repeats. Maps to the "
                                "Recurrence enum via RECURRENCE_MAP. Default "
                                "to 'One-off' when the user doesn't say."
                            ),
                        },
                        "preferred_time": {
                            "type": ["string", "null"],
                            "description": (
                                "Preferred time of day in 24-hour 'HH:MM' "
                                "format (e.g. '08:30'), or null if the user "
                                "gave no specific time."
                            ),
                        },
                        "pet_name": {
                            "type": "string",
                            "description": (
                                "Name of the pet this task is for, used to "
                                "attach it to the right registered Pet. Copy "
                                "the name exactly as the user wrote it."
                            ),
                        },
                    },
                    # Always-present fields. `recurrence` and `preferred_time`
                    # have sensible defaults, so they stay optional.
                    "required": [
                        "title",
                        "duration_minutes",
                        "priority",
                        "category",
                        "pet_name",
                    ],
                },
            },
        },
        "required": ["tasks"],
    },
}

# Haiku 4.5 is plenty for enum-constrained extraction and the one bit of
# reasoning we need (resolving "his coat" -> the right registered pet). Swap to
# "claude-sonnet-5" if you want more headroom on messy, multi-pet input.
MODEL = "claude-haiku-4-5"


def parse_tasks(text: str, pet_names: list[str]) -> list[dict]:
    """Turn a free-text care request into structured task dicts.

    Forces Claude to call ``record_care_tasks`` (via ``tool_choice``) so the
    result is always structured JSON from the tool input — never prose we'd have
    to regex our way through. Today's date and the registered pet names are
    passed in so Claude can anchor relative times ("tonight", "tomorrow") and
    resolve pronouns/possessives ("his coat") to the correct pet.

    Args:
        text: What the user typed, e.g. "Walk Rex tomorrow morning and brush
            his coat, it's a bit matted."
        pet_names: Names of the registered pets, used to attach each task to the
            right one. Copied verbatim into ``pet_name``.

    Returns:
        The ``tasks`` array from the tool call — a list of task dicts matching
        ``INTAKE_TOOL``'s schema. Empty list if no tasks were described.
    """
    client = anthropic.Anthropic()

    today = datetime.date.today().isoformat()
    names = ", ".join(pet_names) if pet_names else "(no pets registered yet)"

    prompt = (
        f"Today's date is {today}.\n"
        f"The registered pets are: {names}.\n\n"
        "Extract every distinct pet care task from the message below and record "
        "them with the record_care_tasks tool. Resolve pronouns and possessives "
        "(e.g. 'his coat', 'her walk') to the matching registered pet, and copy "
        "that pet's name exactly as it appears in the list above. Anchor any "
        "relative times against today's date and return preferred_time in "
        "24-hour HH:MM format.\n\n"
        f"Message:\n{text}"
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        tools=[INTAKE_TOOL],
        # Force the tool so we always get structured JSON back, never prose.
        tool_choice={"type": "tool", "name": INTAKE_TOOL["name"]},
        messages=[{"role": "user", "content": prompt}],
    )

    # With a forced tool_choice the response contains exactly one tool_use block;
    # its input is already validated JSON, so no parsing needed.
    for block in response.content:
        if block.type == "tool_use":
            return block.input.get("tasks", [])

    return []


def to_care_tasks(
    raw: list[dict], owner: Owner
) -> tuple[list[tuple[CareTask, Pet | None]], list[str]]:
    """Turn the raw dicts from :func:`parse_tasks` into ``CareTask`` objects.

    This performs the same mapping app.py does inline when the user clicks
    "Add task" (app.py:137-148) — priority/recurrence through the enum maps,
    ``category`` as-is, ``preferred_time`` parsed from ``"HH:MM"``, and
    ``due_date`` set to today for recurring tasks — but sourced from Claude's
    extraction instead of the form widgets.

    Each raw dict is validated independently inside its own try/except so one
    malformed field (a bad time string, an unexpected enum value) turns into a
    skipped task plus a message, rather than crashing the whole intake. The
    caller is expected to attach each returned task via
    ``owner.add_task(task, pet=pet)``.

    Args:
        raw: The list of task dicts returned by :func:`parse_tasks`.
        owner: The current owner, whose ``pets`` we resolve ``pet_name``
            against (case-insensitively).

    Returns:
        A ``(tasks, errors)`` tuple. ``tasks`` is a list of
        ``(CareTask, pet)`` pairs — ``pet`` is ``None`` when the task named a
        pet we couldn't match (the task is still usable, just unattached).
        ``errors`` is a list of human-readable strings describing any tasks
        that were skipped or pets that couldn't be matched, suitable for
        showing to the user.
    """
    # Case-insensitive lookup from pet name -> Pet, built once up front.
    pets_by_name = {p.name.casefold(): p for p in owner.pets}

    tasks: list[tuple[CareTask, Pet | None]] = []
    errors: list[str] = []

    for index, item in enumerate(raw):
        # A friendly label for error messages, falling back to the position.
        label = item.get("title") or f"task #{index + 1}"
        try:
            # priority/recurrence via the enum maps; category passes through.
            priority = PRIORITY_MAP[item["priority"]]
            recurrence = RECURRENCE_MAP.get(
                item.get("recurrence", "One-off"), Recurrence.NONE
            )

            # preferred_time: parse "HH:MM" into a time only when present.
            preferred_raw = item.get("preferred_time")
            preferred_time = (
                datetime.datetime.strptime(preferred_raw, "%H:%M").time()
                if preferred_raw
                else None
            )

            task = CareTask(
                title=item["title"],
                duration_minutes=int(item["duration_minutes"]),
                priority=priority,
                category=item["category"],
                preferred_time=preferred_time,
                recurrence=recurrence,
                # A recurring task needs a due date so its next occurrence can
                # be dated one step ahead; one-off tasks stay undated.
                due_date=(
                    datetime.date.today()
                    if recurrence is not Recurrence.NONE
                    else None
                ),
            )
        except (KeyError, ValueError, TypeError) as exc:
            # One bad field shouldn't sink the batch — skip and report it.
            errors.append(f"Skipped “{label}”: {exc}")
            continue

        # Resolve the pet by name; leave it unattached (and flag it) on a miss
        # so the user can pick the right pet rather than silently losing the tie.
        pet_name = item.get("pet_name")
        pet = pets_by_name.get(pet_name.casefold()) if pet_name else None
        if pet_name and pet is None:
            errors.append(
                f"Couldn't match pet “{pet_name}” for “{label}” — "
                "added without a pet."
            )

        tasks.append((task, pet))

    return tasks, errors
