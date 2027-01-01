"""Who said it, and what that allows. The tag comes from the calling code, never from the text itself."""
RANK = {"untrusted": 0, "tool_output": 1, "verified_test": 2, "user_direct": 3}
PROMOTABLE = RANK["verified_test"]  # only facts of this rank or above may ever reach an .npa file
BATCH = 1000  # UUIDs per .npa update: about 1,600 would fill the 64 KB of metadata


def rank(authority):
    if authority not in RANK:
        raise ValueError(f"unknown authority {authority!r}, use one of {', '.join(RANK)}")
    return RANK[authority]


def weakest(authority, sources):
    """A derived fact is worth no more than the weakest thing it was derived from."""
    return min([authority, *sources], key=rank)


def decide(authority, value, current):
    """What happens to a new statement about something: current is the fact believed so far, or None.
    claim: kept, never believed. contested: kept and flagged, the stronger fact stands."""
    new = rank(authority)
    if current and current["value"].casefold() == value.casefold() and new <= rank(current["authority"]):
        return "repeat"
    if new == 0:
        return "claim"
    if current is None:
        return "new"
    return "replaced" if new >= rank(current["authority"]) else "contested"


def npa_meta(facts, timestamp):
    """The meta field for NPAFile.append_delta: which facts an update was trained on."""
    return {"source": "memory", "timestamp": timestamp, "label": f"sleep: {len(facts)} facts",
            "authority": weakest("user_direct", [f["authority"] for f in facts]), "node_ids": [f["id"] for f in facts]}
