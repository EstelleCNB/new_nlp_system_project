"""Unit tests for the natural-language intake (nlp_intake.py).

``to_care_tasks`` is pure logic and tested directly. ``parse_tasks`` reaches
the Gemini API, so the client is mocked — the tests assert on how we build the
request and unpack the function-call response, not on the model's behavior.
"""

from datetime import date, time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import nlp_intake
from nlp_intake import parse_tasks, to_care_tasks
from pawpal_system import Owner, Pet, Priority, Recurrence


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_owner(*pet_names):
    """An owner pre-registered with a pet per name given."""
    owner = Owner(name="Caitlyn", available_minutes=120)
    for name in pet_names:
        owner.add_pet(Pet(name=name, species="dog", breed="Mixed", age=3))
    return owner


def raw_task(
    title="Morning walk",
    duration_minutes=30,
    priority="high",
    category="exercise",
    pet_name="Rex",
    **extra,
):
    """A raw task dict shaped like one entry of the tool's ``tasks`` array."""
    item = {
        "title": title,
        "duration_minutes": duration_minutes,
        "priority": priority,
        "category": category,
        "pet_name": pet_name,
    }
    item.update(extra)
    return item


def function_call_response(tasks, name="record_care_tasks"):
    """Fake a Gemini response carrying a single record_care_tasks function call."""
    call = SimpleNamespace(name=name, args={"tasks": tasks})
    return SimpleNamespace(function_calls=[call])


# --------------------------------------------------------------------------- #
# to_care_tasks: happy path & field mapping
# --------------------------------------------------------------------------- #
def test_to_care_tasks_maps_all_fields():
    owner = make_owner("Rex")
    raw = [
        raw_task(
            title="Brush coat",
            duration_minutes=20,
            priority="medium",
            category="grooming",
            preferred_time="15:30",
            recurrence="One-off",
            pet_name="Rex",
        )
    ]

    tasks, errors = to_care_tasks(raw, owner)

    assert errors == []
    assert len(tasks) == 1
    task, pet = tasks[0]
    assert task.title == "Brush coat"
    assert task.duration_minutes == 20
    assert task.priority is Priority.MEDIUM
    assert task.category == "grooming"
    assert task.preferred_time == time(15, 30)
    assert task.recurrence is Recurrence.NONE
    assert pet is owner.pets[0]


def test_to_care_tasks_resolves_pet_case_insensitively():
    owner = make_owner("Rex")
    tasks, errors = to_care_tasks([raw_task(pet_name="rEx")], owner)

    assert errors == []
    _, pet = tasks[0]
    assert pet is owner.pets[0]


def test_to_care_tasks_null_preferred_time_leaves_task_floating():
    owner = make_owner("Rex")
    tasks, _ = to_care_tasks([raw_task(preferred_time=None)], owner)

    task, _ = tasks[0]
    assert task.preferred_time is None


def test_to_care_tasks_missing_preferred_time_key_leaves_task_floating():
    owner = make_owner("Rex")
    # No preferred_time key at all — .get() should default it to None.
    tasks, _ = to_care_tasks([raw_task()], owner)

    task, _ = tasks[0]
    assert task.preferred_time is None


# --------------------------------------------------------------------------- #
# to_care_tasks: recurrence -> due_date coupling
# --------------------------------------------------------------------------- #
def test_to_care_tasks_recurring_gets_today_due_date():
    owner = make_owner("Rex")
    tasks, _ = to_care_tasks([raw_task(recurrence="Daily")], owner)

    task, _ = tasks[0]
    assert task.recurrence is Recurrence.DAILY
    assert task.due_date == date.today()


def test_to_care_tasks_one_off_stays_undated():
    owner = make_owner("Rex")
    tasks, _ = to_care_tasks([raw_task(recurrence="One-off")], owner)

    task, _ = tasks[0]
    assert task.recurrence is Recurrence.NONE
    assert task.due_date is None


def test_to_care_tasks_defaults_missing_recurrence_to_none():
    owner = make_owner("Rex")
    # No recurrence key: to_care_tasks should treat it as One-off.
    tasks, _ = to_care_tasks([raw_task()], owner)

    task, _ = tasks[0]
    assert task.recurrence is Recurrence.NONE


# --------------------------------------------------------------------------- #
# to_care_tasks: pet resolution misses
# --------------------------------------------------------------------------- #
def test_to_care_tasks_unmatched_pet_is_unattached_but_kept():
    owner = make_owner("Rex")
    tasks, errors = to_care_tasks([raw_task(title="Walk", pet_name="Ghost")], owner)

    # The task survives (usable, just unattached) and an error explains why.
    assert len(tasks) == 1
    task, pet = tasks[0]
    assert pet is None
    assert len(errors) == 1
    assert "Ghost" in errors[0]
    assert "Walk" in errors[0]


def test_to_care_tasks_no_pet_name_attaches_nothing_without_error():
    owner = make_owner("Rex")
    item = raw_task()
    del item["pet_name"]

    tasks, errors = to_care_tasks([item], owner)

    _, pet = tasks[0]
    assert pet is None
    assert errors == []  # absent pet_name is not an error, just unattached


# --------------------------------------------------------------------------- #
# to_care_tasks: per-item error isolation
# --------------------------------------------------------------------------- #
def test_to_care_tasks_bad_time_string_skips_only_that_task():
    owner = make_owner("Rex")
    good = raw_task(title="Good")
    bad = raw_task(title="Bad", preferred_time="25:99")  # unparseable time

    tasks, errors = to_care_tasks([good, bad], owner)

    titles = [t.title for t, _ in tasks]
    assert titles == ["Good"]  # only the good one made it through
    assert len(errors) == 1
    assert "Bad" in errors[0]


def test_to_care_tasks_unknown_priority_is_skipped_with_error():
    owner = make_owner("Rex")
    tasks, errors = to_care_tasks(
        [raw_task(title="Weird", priority="urgent")], owner
    )

    assert tasks == []
    assert len(errors) == 1
    assert "Weird" in errors[0]


def test_to_care_tasks_missing_required_field_uses_positional_label():
    owner = make_owner("Rex")
    item = raw_task()
    del item["duration_minutes"]  # KeyError inside the try
    del item["title"]  # so the label falls back to position

    tasks, errors = to_care_tasks([item], owner)

    assert tasks == []
    assert "task #1" in errors[0]


def test_to_care_tasks_empty_list_returns_empty():
    owner = make_owner("Rex")
    assert to_care_tasks([], owner) == ([], [])


# --------------------------------------------------------------------------- #
# parse_tasks: mocked Gemini client
# --------------------------------------------------------------------------- #
def test_parse_tasks_returns_tasks_array_from_function_call():
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = function_call_response(
        [raw_task(title="Walk Rex")]
    )

    with patch.object(nlp_intake.genai, "Client", return_value=fake_client):
        result = parse_tasks("Walk Rex in the morning", ["Rex"])

    assert result == [raw_task(title="Walk Rex")]


def test_parse_tasks_forces_the_intake_function():
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = function_call_response([])

    with patch.object(nlp_intake.genai, "Client", return_value=fake_client):
        parse_tasks("anything", ["Rex"])

    kwargs = fake_client.models.generate_content.call_args.kwargs
    config = kwargs["config"]
    fcc = config.tool_config.function_calling_config
    # Mode ANY restricted to our one function forces structured JSON back.
    assert fcc.mode == "ANY"
    assert list(fcc.allowed_function_names) == [nlp_intake.INTAKE_TOOL["name"]]

    declared = config.tools[0].function_declarations[0]
    assert declared.name == nlp_intake.INTAKE_TOOL["name"]


def test_parse_tasks_prompt_includes_pet_names():
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = function_call_response([])

    with patch.object(nlp_intake.genai, "Client", return_value=fake_client):
        parse_tasks("Walk them", ["Rex", "Milo"])

    prompt = fake_client.models.generate_content.call_args.kwargs["contents"]
    assert "Rex" in prompt and "Milo" in prompt


def test_parse_tasks_returns_empty_when_no_function_call():
    fake_client = MagicMock()
    # No function call on the response — parse_tasks should fall through to [].
    fake_client.models.generate_content.return_value = SimpleNamespace(
        function_calls=[]
    )

    with patch.object(nlp_intake.genai, "Client", return_value=fake_client):
        assert parse_tasks("nothing to do", ["Rex"]) == []
