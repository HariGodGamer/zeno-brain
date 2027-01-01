"""zeno-brain phase 2: a memory in RAM, log on disk. It answers what it is sure about and passes the rest on. See README.md."""
import time
import uuid
from collections import defaultdict, namedtuple
from contextlib import nullcontext

from .graph import Graph
from .provenance import BATCH, PROMOTABLE, decide, npa_meta, rank, weakest
from .reflex import Names, Reflex, capitals, parse, tokens
from .store import DamagedLog, Log

# kind: "reflex" (fixed reply), "memory" (stored fact, reason says if it is disputed) or "route" (reason says why).
# surprise: 0 for something fully known, 1 for something entirely new.
__version__ = "0.1.3"
OPS = ("teach", "rule", "fact", "note", "link", "used", "forget", "promoted")
Answer = namedtuple("Answer", "kind text reason fact surprise")


class Memory:
    def __init__(self, path=None, clock=time.time):
        """path: the log file, created if missing. None keeps everything in RAM only."""
        self.clock, self.graph, self.reflex, self.subjects, self.cues = clock, Graph(), Reflex(), Names(), Names()
        self.entities, self.kinds, self.current, self.claims = {}, {}, {}, defaultdict(list)  # the last two by (name, relation)
        self.log = Log(path) if path else None
        try:
            for record in self.log.read() if self.log else ():
                self._apply(record)
        except BaseException:
            self.close()
            raise

    def _write(self, op, **record):
        record = {"op": op, "time": self.clock(), **record}
        if self.log:
            self.log.append(record)  # on disk first: what this call confirms survives a crash
        return self._apply(record)

    def _apply(self, r):
        if r["op"] not in OPS:
            raise DamagedLog(f"unknown change {r['op']!r}: written by a newer version?")
        return getattr(self, "_" + r["op"])(**{k: v for k, v in r.items() if k not in ("op", "n")})

    # --- what it is told
    def teach(self, relation, wordings, kind=""):
        """Questions that ask for this relation, with {0} for the name. Only the program should call this, never a source.
        kind: who has it, such as "person" or "project". No name has facts of two kinds."""
        Reflex().teach(relation, wordings)  # refuse bad wordings before they reach the log
        self._write("teach", relation=relation, wordings=list(wordings), **({"kind": kind} if kind else {}))

    def _teach(self, time, relation, wordings, kind=""):
        self.reflex.teach(relation, wordings)
        self.kinds[relation] = kind or self.kinds.get(relation, "")

    def rule(self, text, reply):
        """A fixed reply to an exact sentence; case and punctuation do not matter."""
        self._write("rule", text=text, reply=reply)

    def _rule(self, time, text, reply):
        self.reflex.rules[tuple(t for t in tokens(text) if t != ",")] = reply

    def tell(self, name, relation, value, authority, source="", derived_from=()):
        """Store "the relation of name is value". Returns (outcome, id), see provenance.decide for the outcomes."""
        name, value = " ".join(name.split()), " ".join(str(value).split())
        if not tokens(name) or not value or not relation:
            raise ValueError("a fact needs a name, a relation and a value")
        authority = weakest(authority, [self.node(i)["authority"] for i in derived_from])
        key, nodes, kind = (name.casefold(), relation), self.graph.nodes, self.kinds.get(relation)
        if kind and (has := {k for r, k in self.kinds.items() if k and (key[0], r) in self.current} - {kind}):
            raise ValueError(f"{name} is a {has.pop()}, and {relation} belongs to a {kind}: use another name")
        now = self.current.get(key, -1)
        outcome = decide(authority, value, nodes[now] if now >= 0 else None)
        same = [now] if outcome == "repeat" else []
        if outcome in ("claim", "contested"):  # the same claim again is not news either, unless the fact changed since
            same = [i for i in self.claims[key] if i > now and decide(authority, value, nodes[i]) == "repeat"]
        if same:
            return "repeat", nodes[same[0]]["id"]
        node = {"id": str(uuid.uuid4()), "kind": "fact", "text": f"{name}, {relation}: {value}", "name": name,
                "relation": relation, "value": value, "authority": authority, "source": source}
        self._write("fact", node=node | ({"derived_from": list(derived_from)} if derived_from else {}), outcome=outcome)
        return outcome, node["id"]

    def _fact(self, time, node, outcome):
        key, believed = (node["name"].casefold(), node["relation"]), outcome in ("new", "replaced")
        row = self._add(time, node, [node["name"], node["value"]], "current" if believed else outcome)
        if believed:
            if key in self.current:
                self.graph.hide(self.current[key])
                self.graph.nodes[self.current[key]]["state"] = "replaced"
            self.current[key] = row
            self.subjects.add(node["name"], self.entities[key[0]])
        else:
            self.claims[key].append(row)

    def note(self, text, about, authority, source="", kind="habit"):
        """A habit or event in free text, tied to the names it is about. It can be recalled, never given as an answer."""
        rank(authority)
        if kind in ("entity", "fact") or not about or not all(map(tokens, about)):
            raise ValueError("a note needs names to be about, and a kind of its own")
        node = {"id": str(uuid.uuid4()), "kind": kind, "text": text, "authority": authority, "source": source}
        self._write("note", node=node, about=list(about))
        return node["id"]

    def _note(self, time, node, about):
        self._add(time, node, about, "current" if rank(node["authority"]) else "claim")

    def _add(self, time, node, names, state):
        """Add a node and tie it to its names. What is not believed counts as untrusted in the graph."""
        level = rank(node["authority"]) if state == "current" else 0
        row = self.graph.add({**node, "time": time, "state": state, "uses": 0}, level)
        for name in names:
            end = self.entities.get(name.casefold())
            if end is None:
                entity = {"id": str(uuid.uuid5(uuid.NAMESPACE_OID, name.casefold())), "kind": "entity", "text": name}
                end = self.graph.add({**entity, "authority": node["authority"], "time": time}, level)
                self.entities[name.casefold()] = end
            if level > self.graph.rank[end]:
                self.graph.rank[end], self.graph.nodes[end]["authority"] = level, node["authority"]
            if level:
                self.cues.add(name, end)
            self.graph.link(row, end, level, time, float(level >= PROMOTABLE))
        return row

    def link(self, a, b, authority):
        """Associate two nodes, by id or name. Returns False if the graph is full of stronger links."""
        if rank(authority) < 0 or self._row(a) == self._row(b):
            raise ValueError("a link needs two different nodes")
        return self._write("link", a=a, b=b, authority=authority)

    def _link(self, time, a, b, authority):
        return self.graph.link(self._row(a), self._row(b), rank(authority), time)

    # --- what it knows
    def ask(self, text):
        words = tokens(text)
        reply = self.reflex.rules.get(tuple(t for t in words if t != ","))
        if reply is not None:
            return Answer("reflex", reply, "", None, 0.0)
        found = self.subjects.find(words)
        if len(found) != 1 or len(found[0][2]) > 1:
            return Answer("route", None, "more than one name" if found else "no known name", None, 1.0)
        start, end, (row,) = found[0]
        words = *words[:start], "@", *words[end:]
        clear = capitals(text, self.graph.nodes[row]["text"])
        if not clear and (clear is None or words not in self.reflex.exact):
            return Answer("route", None, "maybe a longer name" if clear is None else "no capitals, not a taught wording", None, 1.0)
        relation, reason, surprise = self.reflex.match(parse(words))
        key = self.graph.nodes[row]["text"].casefold(), relation
        if key not in self.current:
            return Answer("route", None, reason or f"{relation} is not known", None, surprise if reason else 1.0)
        fact, against = self.graph.nodes[self.current[key]], self._disputes(key)
        return Answer("memory", fact["value"], f"disputed by {against[-1]['authority']}" if against else "", fact, 0.0)

    def recall(self, cue, k=10, hops=3, least="tool_output"):
        """The k facts and notes most connected to a cue: a text with known names in it, or a list of ids. [(score, node)].
        Only what is believed. least="untrusted" adds claims and contested facts: never show those to a model as facts."""
        rows = [r for *_, rows in self.cues.find(tokens(cue)) for r in rows] if isinstance(cue, str) else [*map(self._row, cue)]
        scores = self.graph.spread(rows, self.clock(), hops)
        scores[rows] = 0
        return [(score, self.graph.nodes[row]) for row, score in self.graph.top(scores, k, rank(least))]

    def node(self, id):
        return self.graph.nodes[self._row(id)]

    def _row(self, id):
        row = self.graph.rows.get(id, self.entities.get(id.casefold()))
        if row is None:
            raise KeyError(f"nothing known as {id!r}")
        return row

    def _disputes(self, key):
        newer = [self.graph.nodes[i] for i in self.claims.get(key, ()) if i > self.current.get(key, i)]  # older ones are settled
        return [claim for claim in newer if claim["state"] == "contested"]

    def conflicts(self):
        """[(believed fact, newer contradicting statement)]. Settle one with forget(), or by telling a new value."""
        return [(self.graph.nodes[self.current[key]], claim) for key in self.claims for claim in self._disputes(key)]

    # --- use, forgetting, promotion
    def used(self, id):
        """This memory really helped: strengthen its links. Call it on confirmed use only, not on every recall."""
        if self.node(id).get("state") != "current":
            raise ValueError("only believed facts and notes can be strengthened")
        self._write("used", id=id)

    def _used(self, time, id):
        self.node(id)["uses"] += 1
        self.graph.warm(self._row(id), time)

    def forget(self, ids):
        """Stop using these facts and notes. The text stays in the log."""
        if any(self.node(i)["kind"] == "entity" for i in ids):
            raise ValueError("forget facts and notes, not names")
        self._write("forget", ids=list(ids))

    def _forget(self, time, ids):
        for row in map(self._row, ids):
            node = self.graph.nodes[row]
            if node["state"] == "current" and node["kind"] == "fact":
                del self.current[node["name"].casefold(), node["relation"]]
            self.graph.hide(row)
            node["state"] = "forgotten"

    def sweep(self):
        """Forget what came from tools or untrusted sources and has faded. Returns the ids."""
        if ids := [self.graph.nodes[i]["id"] for i in self.graph.faded(self.clock())]:
            self.forget(ids)
        return ids

    def promotable(self, min_uses=3):
        """[(facts, meta)] ready to be trained into an .npa update, with meta for NPAFile.append_delta. Only believed facts
        from the user or a verified test, used often enough, and not contradicted by another source of that rank."""
        disputed = {now["id"] for now, claim in self.conflicts() if rank(claim["authority"]) >= PROMOTABLE}
        facts = [self.graph.nodes[i] for i in self.current.values()]
        facts = [f for f in facts if rank(f["authority"]) >= PROMOTABLE and f["uses"] >= min_uses
                 and "promoted" not in f and f["id"] not in disputed]
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))
        return [(facts[i:i + BATCH], npa_meta(facts[i:i + BATCH], stamp)) for i in range(0, len(facts), BATCH)]

    def promoted(self, ids, update):
        """Call this after the .npa update was saved, with something that identifies it."""
        self._write("promoted", ids=list(ids), update=update)

    def _promoted(self, time, ids, update):
        for i in ids:
            self.node(i)["promoted"] = update

    def batch(self):
        """with memory.batch(): many changes with one flush to disk at the end."""
        return self.log.batch() if self.log else nullcontext()

    def close(self):
        if self.log:
            self.log.close()
