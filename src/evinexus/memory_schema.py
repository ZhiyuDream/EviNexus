"""Shared validation for entity aliases and source-backed timeline frames."""

from datetime import date, timedelta
from calendar import monthrange
import json
import re
import unicodedata

STATUS = {"asserted", "planned", "ongoing", "occurred", "cancelled", "hypothetical"}
ROLE = {
    "actor",
    "object",
    "counterparty",
    "place",
    "project",
    "trigger",
    "motivation",
    "condition",
    "method",
    "duration",
    "reference",
    "attribute",
}
QUOTE_PUNCTUATION = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def text(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def key(value):
    return unicodedata.normalize("NFKC", text(value)).casefold()


def predicate(value):
    return re.sub(r"[^a-z0-9]+", "_", key(value)).strip("_")[:80]


def source_span(content, quote):
    value = text(quote)
    if not value:
        return None
    words = value.translate(QUOTE_PUNCTUATION).split()
    match = re.search(
        r"\s+".join(re.escape(word) for word in words), content.translate(QUOTE_PUNCTUATION), re.I
    )
    return [match.start(), match.end()] if match else None


def source_reference(fragment, quotes):
    if not fragment.get("id") or not isinstance(quotes, list) or not quotes:
        return None
    spans = [source_span(fragment.get("content", ""), quote) for quote in quotes]
    if any(span is None for span in spans):
        return None
    return {
        "fragment_id": fragment["id"],
        "spans": [list(span) for span in sorted({tuple(span) for span in spans})],
    }


def database_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def frame_identity(frame):
    """Same assertion with the same source, regardless of argument ordering."""
    canonical = lambda value: json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return canonical({**frame, "arguments": sorted(frame["arguments"], key=canonical)})


def speaker_names(fragment):
    from_source = re.findall(
        r"(?im)^\[(?:user|assistant)\]\[([^\]\n]+)\]", fragment.get("content", "")
    )
    trusted = fragment.get("speaker_names") or []
    return {
        key(name)
        for name in (*from_source, *trusted)
        if key(name) not in ("", "user", "assistant", "system")
    }


def entity_names(entity):
    return {
        key(entity.get("name")),
        *(
            key(alias.get("label"))
            for alias in entity.get("aliases") or ()
            if isinstance(alias, dict)
        ),
    } - {""}


def entity_fields(item, fragment, previous=None):
    previous = previous or {}
    kind = key(previous.get("entity_kind")) or key(item.get("entity_kind"))
    labels = list(previous.get("aliases") or [])
    supplied = item.get("aliases") or []
    for alias in supplied if isinstance(supplied, list) else []:
        if not isinstance(alias, dict):
            continue
        label = text(alias.get("label"))
        if not label or key(label) in {
            key(previous.get("name") or item.get("name")),
            *(key(a["label"]) for a in labels),
        }:
            continue
        ref = source_reference(fragment, [alias.get("quote")])
        if ref and key(label) in key(alias.get("quote")):
            labels.append({"label": label, "source": ref})
    return {**({"entity_kind": kind} if kind else {}), **({"aliases": labels} if labels else {})}


MONTHS = (
    "january february march april may june july august september october november december".split()
)
MONTH_LOOKUP = {
    alias: index for index, month in enumerate(MONTHS, 1) for alias in (month, month[:3])
}
WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
WEEKDAY_LOOKUP = {alias: index for index, day in enumerate(WEEKDAYS) for alias in (day, day[:3])}


def report_day(value):
    stamp = key(value)
    if match := re.search(r"\b\d{4}-\d{2}-\d{2}\b", stamp):
        try:
            return date.fromisoformat(match[0])
        except ValueError:
            return None
    if match := re.search(r"\b(\d{1,2}) ([a-z]+),? (\d{4})\b", stamp):
        if match[2] in MONTH_LOOKUP:
            try:
                return date(int(match[3]), MONTH_LOOKUP[match[2]], int(match[1]))
            except ValueError:
                return None
    return None


def time_value(expression, report):
    """Resolve explicit formats and conservative windows relative to the originating report."""
    value = key(expression).strip(" .,!?")
    value = re.sub(r"^(?:on|in) ", "", value)
    if match := re.fullmatch(r"(\d{4}-\d{2}-\d{2})|(\d{1,2}) ([a-z]+),? (\d{4})", value):
        if day := report_day(match[0]):
            return [day.isoformat(), day.isoformat()], "day"
    if match := re.fullmatch(r"([a-z]+) (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", value):
        if match[1] in MONTH_LOOKUP:
            try:
                day = date(int(match[3]), MONTH_LOOKUP[match[1]], int(match[2]))
                return [day.isoformat(), day.isoformat()], "day"
            except ValueError:
                return None
    if match := re.fullmatch(r"([a-z]+) ((?:19|20)\d{2})", value):
        if match[1] in MONTH_LOOKUP:
            y, m = int(match[2]), MONTH_LOOKUP[match[1]]
            return [date(y, m, 1).isoformat(), date(y, m, monthrange(y, m)[1]).isoformat()], "month"
    if re.fullmatch(r"(?:19|20)\d{2}", value):
        return [value + "-01-01", value + "-12-31"], "year"
    if report is None:
        return None
    offsets = {"today": 0, "yesterday": -1, "last night": -1, "tomorrow": 1, "this morning": 0}
    if value in offsets:
        day = report + timedelta(days=offsets[value])
        return [day.isoformat(), day.isoformat()], "day"
    if value.startswith("last ") and value[5:] in WEEKDAY_LOOKUP:
        delta = (report.weekday() - WEEKDAY_LOOKUP[value[5:]]) % 7 or 7
        day = report - timedelta(days=delta)
        return [day.isoformat(), day.isoformat()], "day"
    if value == "last month":
        end = report.replace(day=1) - timedelta(days=1)
        return [end.replace(day=1).isoformat(), end.isoformat()], "month"
    if value == "last week":
        start = report - timedelta(days=report.weekday() + 7)
        return [start.isoformat(), (report - timedelta(days=1)).isoformat()], "range"
    return None


def validated_frames(payload, fragment, entities, previous_nodes):
    if not isinstance(payload, list):
        return []
    entity_ids = {entity["id"] for entity in entities if entity.get("id")}
    by_name = {}
    for entity in entities:
        if not entity.get("id"):
            continue
        for label in entity_names(entity):
            by_name.setdefault(label, set()).add(entity["id"])
    earlier = {node["id"] for node in previous_nodes if node.get("id")}
    content = fragment.get("content", "")
    report = report_day(fragment.get("conversation_time") or fragment.get("time"))
    frames = []
    for raw in payload:
        if not isinstance(raw, dict):
            continue
        action, status = predicate(raw.get("predicate")), key(raw.get("status"))
        ref = source_reference(fragment, raw.get("quotes"))
        if (
            not action
            or status not in STATUS
            or not ref
            or not isinstance(raw.get("arguments"), list)
        ):
            continue
        args = []
        for item in raw["arguments"]:
            if not isinstance(item, dict) or key(item.get("role")) not in ROLE:
                continue
            role = key(item["role"])
            entity, record = text(item.get("entity_id")), text(item.get("record_id"))
            mention, value = text(item.get("mention")), item.get("value")
            if entity in entity_ids:
                arg = {"role": role, "entity_id": entity}
            elif record in earlier and role in ("reference", "trigger", "motivation", "condition"):
                arg = {"role": role, "record_id": record}
            elif mention:
                matches = by_name.get(key(mention), set())
                arg = (
                    {"role": role, "entity_id": next(iter(matches))}
                    if len(matches) == 1
                    else {"role": role, "mention": mention}
                )
            elif isinstance(value, (str, int, float, bool)) and value != "":
                arg = {"role": role, "value": value}
            else:
                continue
            if arg not in args:
                args.append(arg)
        if not args:
            continue
        frame = {"predicate": action, "status": status, "arguments": args, "source": ref}
        if key(raw.get("polarity")) == "negative":
            frame["polarity"] = "negative"
        if outcome := predicate(raw.get("outcome")):
            if status in ("asserted", "occurred") and not frame.get("polarity"):
                frame["outcome"] = outcome
        for start, end in ref["spans"]:
            if span := source_span(content[start:end], raw.get("time_expression")):
                clock = {"span": [start + span[0], start + span[1]]}
                if resolved := time_value(content[start + span[0] : start + span[1]], report):
                    clock["range"], clock["precision"] = resolved
                frame["event_time"] = clock
                break
        if frame not in frames:
            frames.append(frame)
    return frames
