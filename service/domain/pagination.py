"""Deduplicated rental pagination across competing agencies.

Different agencies can advertise the same physical house.  An agency gives every
ad a set of candidate door numbers (``doors``); a door identifies a house.  An
agency's own ads must occupy distinct doors, so each agency's ads form a
bipartite matching between ads and doors.  Two ads from different agencies may
resolve to the same house only when their candidate sets share a door.

A page must never present the same house twice, no matter which valid door
assignment the agencies eventually settle on: an ad can share a page only with
ads whose possible doors are disjoint from its own doors.  Pages are frozen
when issued so re-reads stay stable, while browsing events that arrive late only
affect pages that have not been built yet.
"""

import json

from .context import code, integer, stamp

# Bounds keep the branch-and-bound independent-set search tractable.
MAX_ADS = 400
MAX_DOORS_PER_AD = 20


def configure(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS rental_catalogs(
            session TEXT PRIMARY KEY, ads TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS rental_views(
            session TEXT NOT NULL, door TEXT NOT NULL, viewed_at TEXT NOT NULL,
            PRIMARY KEY(session, door)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS rental_pages(
            session TEXT NOT NULL, page_no INTEGER NOT NULL, size INTEGER NOT NULL,
            ads TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(session, page_no)
        )
    """)


# --------------------------------------------------------------------------- #
# Input validation and catalog model
# --------------------------------------------------------------------------- #

def _door(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > 64:
        raise ValueError(f"{field} must be a nonempty door code of at most 64 characters")
    return value


def _load_ads(data):
    raw = data.get("ads")
    if not isinstance(raw, list) or not raw:
        raise ValueError("ads must be a nonempty array")
    if len(raw) > MAX_ADS:
        raise ValueError(f"a catalog holds at most {MAX_ADS} ads")
    ads = []
    seen = set()
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError("each ad must be an object")
        ad_id = code(entry.get("id"), f"ads[{index}].id")
        if ad_id in seen:
            raise ValueError(f"duplicate ad id: {ad_id}")
        seen.add(ad_id)
        agency = code(entry.get("agency"), f"ads[{index}].agency")
        doors = entry.get("doors")
        if not isinstance(doors, list) or not doors:
            raise ValueError(f"ad {ad_id} must list at least one candidate door")
        if len(doors) > MAX_DOORS_PER_AD:
            raise ValueError(f"ad {ad_id} lists more than {MAX_DOORS_PER_AD} doors")
        door_set = []
        door_seen = set()
        for door in doors:
            door = _door(door, f"ads[{index}].doors")
            if door not in door_seen:
                door_seen.add(door)
                door_set.append(door)
        rank = integer(entry.get("rank", index), f"ads[{index}].rank", 0)
        ads.append({"id": ad_id, "agency": agency, "doors": door_set,
                    "rank": rank, "index": index})
    return ads


def register_catalog(db, data):
    session = code(data.get("session"), "session")
    ads = _load_ads(data)
    if not feasible(ads):
        raise ValueError("catalog cannot assign every agency's ads to distinct doors")
    existing = db.execute("SELECT 1 FROM rental_pages WHERE session=?", (session,)).fetchone()
    if existing:
        raise ValueError("catalog cannot change after pages have been issued")
    db.execute("DELETE FROM rental_views WHERE session=?", (session,))
    db.execute("""
        INSERT INTO rental_catalogs(session, ads) VALUES(?, ?)
        ON CONFLICT(session) DO UPDATE SET ads=excluded.ads, created_at=CURRENT_TIMESTAMP
    """, (session, json.dumps(ads, ensure_ascii=False)))
    return {"session": session, "ad_count": len(ads),
            "agencies": sorted({ad["agency"] for ad in ads})}


def record_view(db, data):
    session = code(data.get("session"), "session")
    door = _door(data.get("door"), "door")
    stamp(data.get("viewed_at"), "viewed_at")
    db.execute("""
        INSERT INTO rental_views(session, door, viewed_at) VALUES(?, ?, ?)
        ON CONFLICT(session, door) DO UPDATE SET
            viewed_at=min(rental_views.viewed_at, excluded.viewed_at)
    """, (session, door, data["viewed_at"]))
    return {"session": session, "door": door, "viewed_at": data["viewed_at"]}


# --------------------------------------------------------------------------- #
# Bipartite feasibility: one agency's ads each take a distinct candidate door
# --------------------------------------------------------------------------- #

def _matching_for(ads, forced=None):
    """Match ads to distinct doors. ``forced`` pins one ``ad_id`` to one door."""
    forced = dict(forced or {})
    by_id = {ad["id"]: ad for ad in ads}
    pinned = set()
    match = {}

    def augment(ad, visited):
        for door in ad["doors"]:
            if door in visited or door in pinned:
                continue
            visited.add(door)
            owner = next((ad_id for ad_id, used in match.items() if used == door), None)
            if owner is None or augment(by_id[owner], visited):
                match[ad["id"]] = door
                return True
        return False

    for ad in ads:
        if ad["id"] in forced:
            door = forced[ad["id"]]
            if door not in ad["doors"] or door in pinned:
                return None
            pinned.add(door)
            match[ad["id"]] = door
    for ad in ads:
        if ad["id"] in forced:
            continue
        if not augment(ad, set()):
            return None
    return match


def _agency_match(ads):
    """Return a matching ``{ad_id: door}`` or ``None`` when no assignment exists."""
    return _matching_for(ads)


def feasible(ads):
    """A global assignment exists exactly when every agency can match on its own."""
    by_agency = {}
    for ad in ads:
        by_agency.setdefault(ad["agency"], []).append(ad)
    return all(_agency_match(group) is not None for group in by_agency.values())


def feasible_doors(ads):
    """Doors that an ad can occupy in some valid assignment of its agency."""
    by_agency = {}
    for ad in ads:
        by_agency.setdefault(ad["agency"], []).append(ad)
    result = {}
    for group in by_agency.values():
        if _agency_match(group) is None:
            return None
        for ad in group:
            possible = set()
            for door in ad["doors"]:
                if _matching_for(group, {ad["id"]: door}) is not None:
                    possible.add(door)
            result[ad["id"]] = possible
    return result


# --------------------------------------------------------------------------- #
# Maximum independent set with lexicographic tie breaking on the rank order
# --------------------------------------------------------------------------- #

def _best_independent_set(candidates, conflict):
    """Largest independent set; ties resolve toward the earliest rank positions."""
    best = []

    def search(nodes, chosen):
        nonlocal best
        if len(nodes) + len(chosen) <= len(best):
            return
        if not nodes:
            if len(chosen) > len(best):
                best = list(chosen)
            return
        head = nodes[0]
        # Take the earliest-ranked ad whenever its size is not provably worse.
        remaining = [node for node in nodes[1:] if node not in conflict[head]]
        search(remaining, chosen + [head])
        search(nodes[1:], chosen)

    search(candidates, [])
    return best


# --------------------------------------------------------------------------- #
# Page construction
# --------------------------------------------------------------------------- #

def _catalog(db, session):
    row = db.execute("SELECT ads FROM rental_catalogs WHERE session=?", (session,)).fetchone()
    if not row:
        raise ValueError("no catalog registered for this session")
    return json.loads(row["ads"])


def _frozen(db, session, page_no):
    return db.execute(
        "SELECT size, ads FROM rental_pages WHERE session=? AND page_no=?",
        (session, page_no),
    ).fetchone()


def _build_one_page(db, session, page_no, size, as_of, ads):
    """Build one not-yet-frozen page, assuming every earlier page already exists."""
    # Browsing known by the build moment applies from this page onward; a late
    # view arriving after a page was frozen never rewrites that page.
    viewed = {row["door"] for row in db.execute(
        "SELECT door FROM rental_views WHERE session=? AND viewed_at<=?", (session, as_of))}

    sent = set()
    # Doors occupied by each agency's already-issued ads. A different agency
    # cannot reuse them (that would be the same house); an ad's own agency is
    # unaffected because its matching already guarantees distinct doors.
    occupied = {}
    prior = db.execute(
        "SELECT ads FROM rental_pages WHERE session=? AND page_no<? ORDER BY page_no",
        (session, page_no))
    for row in prior:
        for entry in json.loads(row["ads"]):
            sent.add(entry["id"])
            occupied.setdefault(entry["agency"], set()).add(entry["door"])

    def blocked_for(ad):
        foreign = set()
        for agency, doors in occupied.items():
            if agency != ad["agency"]:
                foreign.update(doors)
        return viewed | foreign

    available = [ad for ad in ads if ad["id"] not in sent]
    possible = feasible_doors(available)
    # Stop issuing new pages when the remaining ads cannot be assigned doors.
    if possible is None:
        return {"session": session, "page": page_no, "size": size, "exhausted": True,
                "frozen": False, "ads": []}

    eligible = []
    for ad in available:
        doors = possible[ad["id"]] - blocked_for(ad)
        if doors:
            eligible.append((ad, doors))
    if not eligible:
        return {"session": session, "page": page_no, "size": size, "exhausted": True,
                "frozen": False, "ads": []}

    # Same-agency ads already use disjoint doors by construction; conflicts only
    # arise between agencies whose candidate doors overlap (the same house).
    conflict = {ad["id"]: set() for ad, _ in eligible}
    for left in range(len(eligible)):
        ad_left, doors_left = eligible[left]
        for right in range(left + 1, len(eligible)):
            ad_right, doors_right = eligible[right]
            if ad_left["agency"] != ad_right["agency"] and doors_left & doors_right:
                conflict[ad_left["id"]].add(ad_right["id"])
                conflict[ad_right["id"]].add(ad_left["id"])

    ordered = sorted((ad for ad, _ in eligible),
                     key=lambda ad: (ad["rank"], ad["index"]))
    chosen = set(_best_independent_set([ad["id"] for ad in ordered], conflict)[:size])
    selected = [ad for ad in ordered if ad["id"] in chosen]

    payload = []
    for ad in selected:
        door = sorted(possible[ad["id"]] - blocked_for(ad))[0]
        payload.append({"id": ad["id"], "agency": ad["agency"], "rank": ad["rank"],
                        "door": door})
    db.execute(
        "INSERT INTO rental_pages(session, page_no, size, ads) VALUES(?, ?, ?, ?)",
        (session, page_no, size, json.dumps(payload, ensure_ascii=False)),
    )
    return {"session": session, "page": page_no, "size": size,
            "exhausted": len(selected) < size, "frozen": False, "ads": payload}


def fetch_page(db, data):
    session = code(data.get("session"), "session")
    page_no = integer(data.get("page"), "page", 1)
    size = integer(data.get("size"), "size", 1, 100)
    stamp(data.get("as_of"), "as_of")
    as_of = data["as_of"]

    frozen = _frozen(db, session, page_no)
    if frozen:
        if frozen["size"] != size:
            raise ValueError("a page keeps the size it was first issued with")
        result = json.loads(frozen["ads"])
        return {"session": session, "page": page_no, "size": size, "exhausted": False,
                "frozen": True, "ads": result}

    ads = _catalog(db, session)

    # Pages open strictly in order. Building a missing predecessor here would
    # freeze it against the current request's view snapshot, which would
    # retroactively apply browsing events that arrived late.
    next_page = db.execute(
        "SELECT COALESCE(MAX(page_no), 0) + 1 AS next FROM rental_pages WHERE session=?",
        (session,)).fetchone()["next"]
    if page_no != next_page:
        raise ValueError(f"request page {next_page} before requesting page {page_no}")
    return _build_one_page(db, session, page_no, size, as_of, ads)
