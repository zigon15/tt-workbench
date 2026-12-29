"""Animated flow previews for the current chip selection."""

from collections import defaultdict, deque
from dataclasses import replace
from functools import cached_property

from tt_trace.traffic import paths


class Routes:
    """Project complete flows onto the map once per selection, outside animation."""

    def __init__(self, flows, depths=None):
        self.flows = flows
        self.depths = depths or {}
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
            if len(flows) <= 32 or (depths and len(self.pulses) < 32):
                # The routing tree visits parents first. At a fork the pulse
                # splits, with all branches advancing at the same hop rate.
                depth = {flow.source: 0}
                levels = defaultdict(list)
                for hop in flow.hops:
                    level = depth[hop.start]
                    levels[level].append(hop)
                    depth[hop.end] = level + 1
                self.pulses.append(list(levels.values()))

    @cached_property
    def adjacency(self):
        outgoing, incoming = defaultdict(list), defaultdict(list)
        for edge in self.pairs:
            src, dst, _ = edge
            outgoing[src].append((dst, edge))
            incoming[dst].append((src, edge))
        return {"outgoing": outgoing, "incoming": incoming}

    def connections(self, tile, direction, limit):
        """Minimum transfer depth by endpoint pair. Zero limit means all."""
        depths = {}
        # Follow each direction independently. Turning around at a multicast
        # sender would turn unrelated receivers into upstream connections.
        for name in ("outgoing", "incoming") if direction == "both" else (direction,):
            edges = self.adjacency[name]
            reached = {tile: 0}
            queue = deque([tile])
            while queue:
                point = queue.popleft()
                level = reached[point] + 1
                if limit and level > limit:
                    continue
                for peer, edge in edges.get(point, ()):
                    if peer not in reached:
                        reached[peer] = level
                        queue.append(peer)
                    # Keep parallel NoCs and equal-depth branches, but never
                    # walk back to the origin or around a cycle.
                    if reached[peer] == level:
                        depths[edge] = min(level, depths.get(edge, level))
        return depths

    def project(self, chip, connections, depth):
        """Clip multicast trees to visible branches without changing command totals."""
        flows = []
        depths = {}
        for flow in self.flows:
            targets = []
            hops = {}
            for dst in flow.targets:
                pair = flow.source, dst, flow.noc
                level = connections.get(pair)
                if level is None or level > depth:
                    continue
                targets.append(dst)
                depths[pair] = level
                branch = (
                    flow.hops
                    if len(flow.targets) == 1
                    else paths(chip.width, chip.height, flow.noc, flow.source, (dst,))[0]
                )
                for hop in branch:
                    hops[hop] = None
                for key in (*branch, (flow.source, flow.noc), (dst, flow.noc)):
                    depths[key] = min(level, depths.get(key, level))
            if targets:
                flows.append(replace(flow, targets=tuple(targets), hops=tuple(hops)))
        return Routes(flows, depths)

    def opacity(self, key):
        if not self.depths:
            return 1.0
        return max(0.28, 0.72 ** (self.depths.get(key, 1) - 1))

    def moving(self, progress):
        for levels in self.pulses:
            step = progress * len(levels)
            for hop in levels[int(step)]:
                yield hop, step % 1

    def matching(self, *, link=None, pair=None):
        if link is not None:
            return [flow for flow in self.flows if link in flow.hops]
        if pair is not None:
            src, dst, noc = pair
            return [f for f in self.flows if f.noc == noc and f.source == src and dst in f.targets]
        return []

    def preview_edge(self, chip, link, pair):
        """Highlight only the branches of the largest flow that use this edge."""
        matches = self.matching(link=link, pair=pair)
        if not matches:
            return None
        flow = max(matches, key=lambda f: f.size)
        route = Routes([flow])
        if pair:
            return route.project(chip, {pair: 1}, 1)
        if len(flow.targets) == 1:
            return route
        branches = paths(chip.width, chip.height, flow.noc, flow.source, flow.targets)
        through_link = {
            (flow.source, dst, flow.noc): 1
            for dst, hops in zip(flow.targets, branches, strict=True)
            if link in hops
        }
        return route.project(chip, through_link, 1)
