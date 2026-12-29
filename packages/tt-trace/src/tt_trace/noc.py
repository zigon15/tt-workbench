"""Join TT-Metal NoC traces to device dispatches, in physical NoC 0 coordinates."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import yaml

from tt_topology import Point, Topology

from .artifacts import METAL, SIMULATOR
from .compact import archive_path, read_header, traffic_files, traffic_index
from .traffic import core_usage, measure


def topology_for_run(path):
    for file in (
        path / "inputs/soc_descriptor.yaml",
        SIMULATOR / "soc_descriptor.yaml",
        METAL / "tt_metal/soc_descriptors/blackhole_140_arch.yaml",
    ):
        if file.is_file():
            return Topology(
                yaml.safe_load(file.read_text()), captured=file.parent == path / "inputs"
            )
    return None


@dataclass(frozen=True)
class Transfer:
    issuer: Point
    peers: tuple[Point, ...]
    noc: int
    kind: str
    size: int
    timestamp: int
    proc: str
    vc: int | None
    src_addr: int | None = None
    dst_addr: int | None = None

    @property
    def read(self):
        return self.kind.startswith("READ")

    @property
    def source(self):
        if self.read:
            return self.peers[0] if self.peers else None
        return self.issuer

    @property
    def destinations(self):
        return (self.issuer,) if self.read else self.peers

    @property
    def flow_key(self):
        return self.noc, self.source, self.destinations

    def edges(self):
        # sx/sy is the RISC issuing the command. Read data returns to that RISC.
        for point in self.peers:
            yield (point, self.issuer) if self.read else (self.issuer, point)

    @classmethod
    def parse(cls, row, topology):
        kind = row["type"]
        if (
            not kind.startswith(("READ", "WRITE"))
            or row.get("noc") not in ("NOC_0", "NOC_1")
            or any(k in kind for k in ("SET_STATE", "SET_TRID", "BARRIER", "FLUSH"))
        ):
            return None
        peers = ()
        if "mcast_start_x" in row:
            x0, x1 = sorted([row["mcast_start_x"], row["mcast_end_x"]])
            y0, y1 = sorted([row["mcast_start_y"], row["mcast_end_y"]])
            peers = tuple(
                (x, y)
                for (x, y), name in topology.tiles.items()
                if name == "Tensix" and x0 <= x <= x1 and y0 <= y <= y1
            )
        elif "dx" in row and "dy" in row and "WITH_STATE" not in kind:
            # With-state commands can have placeholder coordinates in older exports.
            peers = ((row["dx"], row["dy"]),)
        src_addr, dst_addr = row.get("src_addr"), row.get("dst_addr")
        if row.get("address_format") == "local_remote_v1":
            local, remote = row.get("local_addr"), row.get("remote_addr")
            src_addr, dst_addr = (remote, local) if kind.startswith("READ") else (local, remote)
        return cls(
            (row["sx"], row["sy"]),
            peers,
            int(row["noc"][-1]),
            kind,
            int(row["num_bytes"]),
            row["timestamp"],
            row["proc"],
            row.get("vc"),
            src_addr,
            dst_addr,
        )


@dataclass
class Traffic:
    cores: dict = field(default_factory=lambda: defaultdict(set))
    transfers: list[Transfer] = field(default_factory=list)
    starts: dict = field(default_factory=dict)
    ends: dict = field(default_factory=dict)
    ticks: int | None = None
    buffer_events: list = field(default_factory=list)

    def record_kernel(self, row):
        if row.get("zone") not in ("BRISC-KERNEL", "NCRISC-KERNEL"):
            return
        key = (row["sx"], row["sy"]), row["proc"]
        phase = row["zone_phase"]
        if phase not in ("ZONE_START", "ZONE_END"):
            self.starts[key] = None
            return
        target = self.starts if phase == "ZONE_START" else self.ends
        target[key] = row["timestamp"] if key not in target else None

    def finish(self):
        """Bound commands by matched BRISC/NCRISC kernel markers, not individual packet latency."""
        self.transfers.sort(key=lambda t: t.timestamp)
        if not self.starts or self.starts.keys() != self.ends.keys():
            return
        for key, start in self.starts.items():
            if start is None or self.ends[key] is None or self.ends[key] <= start:
                return
        for t in self.transfers:
            key = t.issuer, t.proc
            if key not in self.starts or not self.starts[key] <= t.timestamp <= self.ends[key]:
                return
        self.ticks = max(self.ends.values()) - min(self.starts.values())

    def residency_counts(self):
        """Count recorded evidence independently of the patch selection."""
        actions = Counter(e["cb_event"] for e in self.buffer_events)
        return {
            "transfers": len(self.transfers),
            "addressed": sum(
                t.src_addr is not None and t.dst_addr is not None for t in self.transfers
            ),
            "reserve": actions["reserve"],
            "push": actions["push"],
            "pop": actions["pop"],
            "compute_push": sum(
                e["proc"].startswith("TRISC") and e["cb_event"] == "push"
                for e in self.buffer_events
            ),
            "compute_pop": sum(
                e["proc"].startswith("TRISC") and e["cb_event"] == "pop" for e in self.buffer_events
            ),
        }

    def summary(self, transfers=None):
        """Count one injection per command, including multicast."""
        by_noc = Counter()
        by_source = Counter()
        for t in self.transfers if transfers is None else transfers:
            by_noc[t.noc] += t.size
            by_source[t.source, t.noc] += t.size

        def volume(size):
            return {"bytes": size, "bytes_per_tick": size / self.ticks if self.ticks else None}

        return {
            "ticks": self.ticks,
            "cores": len(self.cores),
            "networks": [volume(by_noc[n]) for n in range(2)],
            "sources": [
                {"xy": point, "noc": noc, **volume(size)}
                for (point, noc), size in by_source.most_common()
            ],
        }


def clock_mhz(run):
    if snapshot := archive_path(run):
        return read_header(snapshot)["clock_mhz"]
    path = run / "traces/metal/.logs/profile_log_device.csv"
    if path.is_file():
        with path.open() as stream:
            match = re.search(r"CHIP_FREQ\[MHz\]:\s*(\d+)", stream.readline())
        if match and int(match[1]) > 0:
            return int(match[1])
    return None


_DISPATCH = re.compile(r"noc_trace_dev(\d+).*_ID(\d+)\.json")


def dispatch_key(filename):
    if identity := _DISPATCH.fullmatch(filename):
        return tuple(map(int, identity.groups()))


def _read_groups(files, topology):
    records = defaultdict(Traffic)
    if topology is None:
        return records
    for filename, rows in files:
        identity = dispatch_key(filename)
        if not identity:
            continue
        device, dispatch = identity
        for row in rows:
            if (row.get("src_device_id"), row.get("run_host_id")) != (device, dispatch):
                continue
            group = records[device, dispatch]
            if row.get("cb_event"):
                group.buffer_events.append(row)
                continue
            point = row["sx"], row["sy"]
            group.cores[point].add(row["proc"])
            group.record_kernel(row)
            if row.get("type"):
                item = Transfer.parse(row, topology)
                if item:
                    group.transfers.append(item)
    for group in records.values():
        group.finish()
    return records


def read_traffic(run, topology):
    return _read_groups(traffic_files(run), topology)


def residency_coverage(run, events, chip):
    """Count observed payload addresses and queue operations without running the estimator."""
    for event, group in _event_groups(run, events, chip):
        yield event["id"], group.residency_counts()


def residency_totals(counts, events):
    totals = Counter()
    for row in counts:
        totals.update(row)
        totals["dispatches"] += 1
    totals["selected"] = sum(e.get("dispatch_id") is not None for e in events)
    return dict(totals)


def _event_groups(run, events, chip):
    if chip is None:
        return
    # Only retain the files for one dispatch in memory. Several files may
    # contribute to one dispatch; preserve file order and the trace event order.
    with traffic_index(run) as (names, read):
        files = defaultdict(list)
        for name in names:
            files[dispatch_key(name)].append(name)
        for event in events:
            key = event.get("device"), event.get("dispatch_id")
            if paths := files.get(key):
                groups = _read_groups(((name, read(name)) for name in paths), chip)
                if key in groups:
                    yield event, groups[key]
                del groups


def iter_summaries(run, events):
    chip = topology_for_run(run)
    for event, group in _event_groups(run, events, chip):
        summary = group.summary()
        summary["active_cores"], summary["total_cores"] = core_usage(chip, group) or (None, None)
        data = measure(chip, group, group.transfers)
        summary["modeled_links"] = [
            {
                "noc": link.noc,
                "from": link.start,
                "to": link.end,
                "wrap": link.wraps,
                **{key: row[key] for key in ("bytes", "bytes_per_tick", "commands", "flows")},
            }
            for link, row in sorted(data.links.items(), key=lambda pair: -pair[1]["bytes"])
        ]
        for source in summary["sources"]:
            source["kind"] = chip.tiles.get(source["xy"], "unknown")
            source["dram_channel"] = chip.bank.get(source["xy"])
        summary.update(
            event_id=event["id"],
            device=event["device"],
            dispatch_id=event["dispatch_id"],
            transfers=len(group.transfers),
            residency=group.residency_counts(),
        )
        yield summary
        del data, group


def summarize(run, events):
    return list(iter_summaries(run, events))
