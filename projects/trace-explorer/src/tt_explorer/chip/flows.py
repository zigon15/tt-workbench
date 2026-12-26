"""Animated flow previews for the current chip selection."""

from collections import defaultdict


class Routes:
    """Project complete flows onto the map once per selection, outside animation."""

    def __init__(self, flows):
        self.flows = flows
        self.sources = set()
        self.receivers = set()
        self.pairs = set()
        self.last_hops = set()
        self.links = set()
        self.pulses = []
        for flow in flows:
            if not flow.hops:
                continue
            self.sources.add((flow.source, flow.noc))
            targets = set(flow.targets)
            for point in targets:
                self.receivers.add((point, flow.noc))
                if point != flow.source:
                    self.pairs.add((flow.source, point, flow.noc))
            self.links.update(flow.hops)
            self.last_hops.update(h for h in flow.hops if h.end in targets)
            if len(flows) <= 32:
                # The routing tree visits parents first. At a fork the pulse
                # splits, with all branches advancing at the same hop rate.
                depth = {flow.source: 0}
                levels = defaultdict(list)
                for hop in flow.hops:
                    level = depth[hop.start]
                    levels[level].append(hop)
                    depth[hop.end] = level + 1
                self.pulses.append(list(levels.values()))

    def moving(self, progress):
        for levels in self.pulses:
            step = progress * len(levels)
            for hop in levels[int(step)]:
                yield hop, step % 1

    def matching(self, *, link=None, pair=None, tile=None):
        if link is not None:
            return [flow for flow in self.flows if link in flow.hops]
        if pair is not None:
            src, dst, noc = pair
            return [f for f in self.flows if f.noc == noc and f.source == src and dst in f.targets]
        if tile is not None:
            return [f for f in self.flows if f.source == tile or tile in f.targets]
        return []
