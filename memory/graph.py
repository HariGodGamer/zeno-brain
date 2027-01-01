"""Nodes and weighted links in RAM. A cue activates its node, activation spreads over the links for up to 3 hops, and the
most activated nodes come back. Links get stronger by confirmed use and fade with time."""
import numpy as np

HALF_LIFE = 30 * 86400.0  # seconds until an unused link has lost half its heat
DAMPING, UNTRUSTED, MAX_HEAT, LINKS_PER_NODE = 0.5, 0.1, 8.0, 10


class Graph:
    def __init__(self):
        self.nodes, self.rows, self.links, self.count = [], {}, {}, 0  # rows: id -> row. links: (row, row) -> link
        self.rank, self.seen = np.zeros(1024, np.int8), np.zeros(1024, bool)  # per node; seen: may come back from recall
        self.a, self.b = np.zeros(4096, np.intp), np.zeros(4096, np.intp)
        self.keep, self.heat, self.last = np.zeros(4096), np.zeros(4096), np.zeros(4096)
        self.trust = np.zeros(4096, np.int8)
        self._flow = None

    def add(self, node, rank):
        row = len(self.nodes)
        if row == len(self.rank):
            self.rank, self.seen = (np.concatenate([x, np.zeros_like(x)]) for x in (self.rank, self.seen))
        self.nodes.append(node)
        self.rows[node["id"]] = row
        self.rank[row], self.seen[row], self._flow = rank, node["kind"] != "entity", None
        return row

    def hide(self, row):
        """The node stays on record but no longer takes part."""
        self.rank[row], self.seen[row], self._flow = -1, False, None

    def link(self, a, b, rank, now, keep=0.0):
        """keep: the strength that never fades, 1 for the links that hold a fact together. A full graph gives up its weakest
        free link of the same rank or below, so a flood of untrusted links cannot push out trusted ones. False: no room."""
        key = (min(a, b), max(a, b))
        slot, heat = self.links.get(key), 1.0
        if slot is not None:
            if self.trust[slot] > rank:
                return True  # a weaker source cannot touch a stronger link, not even to refresh it
            keep, heat = max(keep, self.keep[slot]), max(heat, self.heat[slot])
        elif self.count < LINKS_PER_NODE * len(self.nodes):
            slot, self.count = self.count, self.count + 1
            if slot == len(self.a):
                for name in ("a", "b", "keep", "heat", "last", "trust"):
                    setattr(self, name, np.concatenate([getattr(self, name), np.zeros_like(getattr(self, name))]))
        else:
            weak = np.flatnonzero((self.trust[:self.count] <= rank) & (self.keep[:self.count] < 1))
            if not len(weak):
                return False
            slot = int(weak[np.argmin(self.strength(now)[weak])])
            del self.links[int(self.a[slot]), int(self.b[slot])]
        self.links[key], (self.a[slot], self.b[slot]) = slot, key
        self.keep[slot], self.heat[slot], self.last[slot], self.trust[slot], self._flow = keep, heat, now, rank, None
        return True

    def strength(self, now):
        n = self.count
        return self.keep[:n] + self.heat[:n] * np.exp2(np.minimum(self.last[:n] - now, 0) / HALF_LIFE)

    def warm(self, row, now):
        """Confirmed use: strengthen every trusted link of this node, up to a limit."""
        links = np.flatnonzero(((self.a[:self.count] == row) | (self.b[:self.count] == row)) & (self.trust[:self.count] > 0))
        heat = self.heat[links] * np.exp2(np.minimum(self.last[links] - now, 0) / HALF_LIFE)
        self.heat[links], self.last[links], self._flow = np.minimum(heat + 1, MAX_HEAT), now, None

    def _refresh(self, now):
        n, a, b, s = len(self.nodes), self.a[:self.count], self.b[:self.count], self.strength(now)
        rank = np.minimum(np.minimum(self.rank[a], self.rank[b]), self.trust[:self.count])
        solid, loose = np.where(rank > 0, s, 0), np.flatnonzero(rank == 0)
        scale = 1 / np.sqrt(np.maximum(np.bincount(a, solid, n) + np.bincount(b, solid, n), 1))  # or busy nodes drown the rest
        la, lb = a[loose], b[loose]
        self._flow = (now, a, b, solid * scale[a] * scale[b], la, lb, s[loose] * scale[la] * scale[lb])

    def spread(self, cues, now, hops=3):
        """Activation of every node. Untrusted nodes receive a little at the very end and pass nothing on, so nothing
        untrusted can change the score of a trusted node."""
        if self._flow is None or not 0 <= now - self._flow[0] < 3600:
            self._refresh(now)
        _, a, b, flow, la, lb, lflow = self._flow
        n = len(self.nodes)
        wave = np.zeros(n)
        wave[list(cues)] = 1
        total = wave.copy()
        for _ in range(hops):
            wave = DAMPING * (np.bincount(b, wave[a] * flow, n) + np.bincount(a, wave[b] * flow, n))
            total += wave
        if len(la):
            extra = np.bincount(lb, total[la] * lflow, n) + np.bincount(la, total[lb] * lflow, n)
            total += np.where(self.rank[:n] == 0, UNTRUSTED * extra, 0)
        return total

    def top(self, scores, k, least):
        """The k best (row, score), at least of rank `least`."""
        scores = np.where(self.seen[:len(scores)] & (self.rank[:len(scores)] >= least), scores, 0)
        best = np.argpartition(scores, -k)[-k:] if k < len(scores) else np.arange(len(scores))
        return [(int(i), float(scores[i])) for i in best[np.argsort(-scores[best], kind="stable")] if scores[i] > 0]

    def faded(self, now, floor=0.05):
        """Nodes below verified_test whose links have all faded."""
        s, n = self.strength(now), len(self.nodes)
        best = np.zeros(n)
        for end in (self.a, self.b):
            np.maximum.at(best, end[:self.count], s)
        return [int(i) for i in np.flatnonzero((best < floor) & (self.rank[:n] >= 0) & (self.rank[:n] < 2) & self.seen[:n])]

