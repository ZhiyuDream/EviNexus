from collections import Counter
from hashlib import sha256
import re
from .records import compact


def normalized(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


def apply_stable_result(
    response, categories, eligible, rows, fragments, pending_review, vectors, *, visible_categories
):
    """Apply one incremental patch. Similarity can defer proposals for verification."""
    import numpy as np
    from evinexus.search.evidence import SemanticEvidence

    stats = Counter()
    queued = {}
    assigned = set()
    notes = []

    def cluster_id(value):
        return (
            int(value)
            if str(value).isascii() and str(value).isdigit() and len(str(value)) < 20
            else None
        )

    def member_ids(value, allowed):
        if not isinstance(value, list):
            stats["invalid_member_lists"] += 1
            return set()
        good = {i for i in value if type(i) is int and i in allowed and fragments.get(rows[i][0])}
        stats["invalid_member_ids"] += sum(type(i) is not int or i not in good for i in value)
        return good

    ranker = SemanticEvidence()
    general_terms = set(
        ranker.terms(
            "based connection relationship experience identity "
            "routine practice progress aspects activities effect details "
            "specific wellbeing role well known general new different shared project"
        )
    )

    def terms(text):
        return {
            term[:-1] if len(term) > 3 and term.endswith("s") else term
            for term in ranker.terms(text)
        }

    title_frequency = Counter(term for item in categories.values() for term in terms(item["title"]))

    def title_anchors(title):
        # A named possessive title supplies a literal boundary cue. This is a
        # review aid for narrow legacy scopes, not a person-ID equality test.
        parts = re.split(r"['’]s\s+", title, maxsplit=1)
        if len(parts) != 2:
            return set()
        head = re.split(r"\b(?:for|at|including)\b", parts[1], maxsplit=1, flags=re.I)[0]
        if terms(head) & terms("discussion dialogue conversation exchange"):
            return set()
        anchors = terms(head) - terms(parts[0]) - general_terms
        if anchors and {"project", "internship"} & terms(head):
            rare = min(title_frequency[w] for w in anchors)
            anchors = {w for w in anchors if title_frequency[w] <= rare + 1}
        return anchors

    def source_frame(entry, i):
        facts = rows[entry][2]
        return facts[i] if type(i) is int and 0 <= i < len(facts) and facts[i][4] else None

    def frame_terms(frame):
        values = [label for role, label in frame[2] if role != "counterparty"]
        return terms(" ".join([frame[0].replace("_", " "), *map(str, values), *frame[4]]))

    def witnessed(category, entry, proof, allow_archived=False):
        if not proof or len(proof) not in (2, 4):
            return "missing_frame_witness"
        current = source_frame(entry, proof[1])
        if current is None:
            return "invalid_frame_witness"
        needed = title_anchors(category["title"])
        if "pet" in needed and "owner" in terms(current[0].replace("_", " ")):
            owner = re.split(r"['’]s\s+", category["title"], maxsplit=1)[0]
            recipient = next((label for role, label in current[2] if role == "owner"), None)
            if not recipient and current[0].startswith(("praise_", "congratulate_")):
                recipient = next(
                    (label for role, label in current[2] if role == "counterparty"), None
                )
            if (
                recipient
                and "and" not in normalized(owner).split()
                and "&" not in owner
                and normalized(recipient) != normalized(owner)
            ):
                return "explicit_owner_role_needs_confirmation"
        older = None
        if len(proof) == 4:
            anchor = proof[2]
            if (
                type(anchor) is not int
                or anchor == entry
                or (
                    anchor not in eligible
                    and not (allow_archived and anchor in category["members"])
                )
                or fragments.get(rows[anchor][0]) != fragments.get(rows[entry][0])
                or source_frame(anchor, proof[3]) is None
            ):
                return "invalid_source_bridge"
            older = source_frame(anchor, proof[3])
        # A creation fact names a new activity. An explicitly activity-based
        # relationship needs evidence it belongs to that organizing activity.
        if (
            "-based " in category["title"].casefold()
            and current[0].startswith(("start_", "launch_", "form_"))
            and any(role in ("object", "activity") and value for role, value in current[2])
            and needed
            and not needed & frame_terms(current)
            and (older is None or not needed & frame_terms(older))
        ):
            return "independent_activity_needs_confirmation"
        # Absence of literal subject/activity wording is not a contradiction.
        return None

    def verify_links(cid, members, proposal, allow_archived):
        category = categories[cid] if cid is not None else proposal
        raw = proposal.get("witnesses") or []
        if not isinstance(raw, list):
            raw = []
        witnesses = {
            item[0]: item
            for item in raw
            if isinstance(item, list) and item and type(item[0]) is int and 2 <= len(item) <= 4
        }
        ok = set()
        for entry in members:
            proof = witnesses.get(entry)
            if proposal.get("_exact_duplicate") and not proof:
                proof = next(
                    (
                        [entry, i]
                        for i, _ in enumerate(rows[entry][2])
                        if not witnessed(category, entry, [entry, i])
                    ),
                    None,
                )
            why = witnessed(category, entry, proof, allow_archived)
            if why:
                if cid is not None:
                    pid = f"l{cid}-{entry}"
                    queued[pid] = {
                        "kind": "membership",
                        "title": category["title"],
                        "scope": category["scope"],
                        "members": [entry],
                        "candidates": [cid],
                        "witness": proof,
                        "reason": why,
                    }
                stats["membership_needs_review"] += 1
                notes.append(
                    {
                        "type": "membership_needs_review",
                        "id": cid,
                        "entry": entry,
                        "witness": proof,
                        "reason": why,
                        **({"proposed_scope": category["scope"]} if cid is None else {}),
                    }
                )
            else:
                ok.add(entry)
                witnesses[entry] = proof
        return ok, witnesses

    def attach(cid, members, proposal, operation):
        category = categories[cid]
        bypass = operation == "exact_duplicate_links"
        witnesses = {}
        if bypass:
            proposal = proposal | {"_exact_duplicate": True}
        members, witnesses = verify_links(cid, members, proposal, operation == "reviewed_links")
        additions = members - category["members"]
        category["members"].update(additions)
        assigned.update(members)
        stats[operation] += len(additions)
        if additions:
            notes.append(
                {
                    "type": "verified_memberships",
                    "id": cid,
                    "witnesses": [witnesses[i] for i in sorted(additions)],
                }
            )
        aspect = proposal.get("scope_addition")
        if isinstance(aspect, str) and normalized(aspect):
            raw_citations = proposal.get("scope_evidence")
            cited = member_ids(raw_citations, additions)
            old = category["scope"]
            norm_aspect = normalized(aspect)
            complete = cited and (len(cited) == len(raw_citations))
            if complete and norm_aspect not in normalized(old):
                category["scope"] = (
                    old.rstrip(". ") + ". Also includes " + aspect.strip().rstrip(". ") + "."
                )
                stats["scope_updates"] += 1
                notes.append(
                    {
                        "type": "scope_extension",
                        "id": cid,
                        "before": old,
                        "after": category["scope"],
                        "source_entries": sorted(cited),
                        **({"witnesses": [witnesses[i] for i in sorted(cited)]}),
                    }
                )
            else:
                stats["scope_extensions_unchanged"] += 1

    def has_distinct_sources(ids):
        sources = [
            {normalized(q) for frame in rows[i][2] for q in frame[4] if normalized(q)} for i in ids
        ]
        return any(a - b and b - a for index, a in enumerate(sources) for b in sources[index + 1 :])

    def identity_key(value):
        if (
            not isinstance(value, list)
            or len(value) != 3
            or not all(isinstance(s, str) and normalized(s) for s in value)
        ):
            return None
        return tuple(map(normalized, value[1:]))

    def handle(proposal, pid, reviewed=()):
        members = set(proposal["members"])
        identity = identity_key(proposal["identity"])
        label = normalized(proposal["title"])
        scope = normalized(proposal["scope"])
        suspects = []
        prior = {cid: c for cid, c in categories.items() if cid not in reviewed}
        blocks = [
            {
                "id": cid,
                "start": 0,
                "part": 0,
                "terms": Counter(ranker.terms(c["title"] + " " + c["scope"])),
            }
            for cid, c in prior.items()
        ]
        lexical = ranker.rank_bm25_blocks(proposal["title"] + " " + proposal["scope"], blocks)
        near = {b["id"] for b in lexical[:8] if b["score"] > 0}
        name_words = set(ranker.terms(proposal["title"]))
        for cid, c in prior.items():
            old_identity = identity_key(c.get("identity"))
            same_scope = scope == normalized(c["scope"])
            same_label = label == normalized(c["title"])
            if same_scope and (old_identity == identity or (old_identity is None and same_label)):
                attach(
                    cid,
                    members,
                    {"witnesses": proposal.get("witnesses", [])},
                    "exact_duplicate_links",
                )
                stats["exact_duplicate_proposals"] += 1
                notes.append({"type": "exact_duplicate", "id": cid, "proposal": proposal})
                return
            if same_scope or same_label or old_identity == identity:
                suspects.append(cid)
                continue
            if cid not in near or (old_identity and old_identity[0] != identity[0]):
                continue
            old_words = set(ranker.terms(c["title"]))
            overlap = len(name_words & old_words) / max(1, len(name_words | old_words))
            similarities = vectors[sorted(members)] @ vectors[sorted(c["members"])].T
            proximity = float(np.max(similarities, axis=1).mean())
            if (overlap >= 0.5 and proximity >= 0.74) or (
                len(name_words & old_words) >= 2 and proximity >= 0.90
            ):
                suspects.append(cid)
        if suspects:
            queued[pid] = proposal | {"candidates": suspects}
            stats["deferred_proposals"] += 1
            notes.append({"type": "deferred", "proposal_id": pid, "candidates": suspects})
            return
        cid = max(categories, default=0) + 1
        categories[cid] = {k: proposal[k] for k in ("title", "scope", "identity")} | {
            "members": members
        }
        assigned.update(members)
        stats["new_categories"] += 1
        stats["new_links"] += len(members)
        notes.append(
            {"type": "created", "id": cid, "proposal_id": pid, "rationale": proposal["why_new"]}
        )
        notes.append({"type": "created_memberships", "id": cid, "witnesses": proposal["witnesses"]})

    for item in response["existing"]:
        if isinstance(item, list) and len(item) == 2:
            item = {"category": item[0], "members": item[1]}
        cid = cluster_id(item.get("category")) if isinstance(item, dict) else None
        if cid not in visible_categories or cid not in categories:
            stats["invalid_or_unoffered_categories"] += 1
            continue
        attach(cid, member_ids(item.get("members"), eligible), item, "existing_links")

    decisions = {
        row.get("proposal"): row
        for row in response.get("reviews", [])
        if isinstance(row, dict) and isinstance(row.get("proposal"), str)
    }
    for pid, proposal in pending_review.items():
        item = decisions.get(pid, {})
        cid = cluster_id(item.get("category"))
        reason = item.get("reason")
        known = [c for c in proposal["candidates"] if c in visible_categories]
        if (
            proposal.get("kind") == "membership"
            and known
            and set(proposal["members"]) <= categories[known[0]]["members"]
        ):
            stats["membership_resolved_in_current_patch"] += 1
        elif (
            isinstance(reason, str)
            and reason.strip()
            and item.get("decision") == "attach"
            and cid in known
        ):
            attach(cid, set(proposal["members"]), item, "reviewed_links")
            stats["reviewed_attach"] += 1
            notes.append({"type": "review_attach", "proposal_id": pid, "id": cid, "reason": reason})
        elif proposal.get("kind") == "membership" and item.get("decision") == "drop":
            stats["reviewed_membership_drop"] += 1
            notes.append({"type": "review_membership_drop", "proposal_id": pid, "reason": reason})
        elif (
            proposal.get("kind") != "membership"
            and isinstance(reason, str)
            and reason.strip()
            and item.get("decision") == "publish"
            and known
        ):
            handle(proposal, pid, reviewed=known)
            stats["reviewed_publish_decisions"] += 1
            notes.append({"type": "review_publish", "proposal_id": pid, "reason": reason})
        else:
            queued[pid] = proposal
            stats["review_carried"] += 1

    for item in response["new"]:
        if not isinstance(item, dict):
            stats["invalid_proposals"] += 1
            continue
        title, scope, why = (item.get(k) for k in ("title", "scope", "why_new"))
        if (
            not all(isinstance(s, str) and normalized(s) for s in (title, scope, why))
            or identity_key(item.get("identity")) is None
        ):
            stats["invalid_proposals"] += 1
            continue
        members = member_ids(item.get("members"), eligible)
        witnesses = {}
        members, witnesses = verify_links(None, members, item, False)
        if len(members) < 2 or not has_distinct_sources(members):
            stats["insufficient_distinct_source_evidence"] += 1
            continue
        proposal = {
            "title": title.strip(),
            "scope": scope.strip(),
            "identity": item["identity"],
            "members": sorted(members),
            "why_new": why.strip(),
        }
        proposal["witnesses"] = [witnesses[i] for i in sorted(members)]
        pid = (
            "p"
            + sha256(
                compact(
                    [
                        normalized(title),
                        normalized(scope),
                        identity_key(item["identity"]),
                        sorted(members),
                    ]
                ).encode()
            ).hexdigest()[:16]
        )
        if pid not in queued:
            handle(proposal, pid)
        else:
            stats["already_queued"] += 1
    return assigned, queued, stats, notes
