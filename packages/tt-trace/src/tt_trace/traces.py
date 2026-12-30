"""Offline readers for the profiler's CPU events and TT-Metal Tracy messages."""

import csv
import json
import re
from collections import Counter

from .artifacts import load
from .worker_log import read_worker_log, refresh_failure


def markers(location):
    return list(
        dict.fromkeys(
            f"{graph}:{name}"
            for graph, name in re.findall(
                r"TTPFX_(tt_(?:forward|backward)(?:_\d+)?)__(\w+?)_END", location
            )
        )
    )


def graph_indexes(run):
    """Only graph exports contain nodes. BatchNorm probe metadata stores layer epsilons."""
    return (p for p in (run / "graphs").glob("*.json") if p.name != "batchnorm.json")


def graph_nodes(run):
    return {n["id"]: n for file in graph_indexes(run) for n in load(file)["nodes"]}


def lowering(run):
    """Index explicit source markers in the exported IR, resolving local aliases per file."""
    records = []
    for path in sorted((run / "graphs/irs").glob("*.mlir")):
        lines = path.read_text().splitlines()
        aliases = {}
        for line in lines:
            match = re.match(r"^(#loc\d*) = (.*)", line)
            if match:
                aliases[match[1]] = match[2]

        def origins(text, aliases=aliases):
            ids = markers(text)
            pending = re.findall(r"#loc\d*", text)
            seen = set()
            while pending:
                name = pending.pop()
                if name not in seen:
                    seen.add(name)
                    loc = aliases.get(name, "")
                    ids.extend(markers(loc))
                    pending.extend(re.findall(r"#loc\d*", loc))
            return sorted(set(ids))

        for number, line in enumerate(lines, 1):
            op = re.search(r'=\s*"?(stablehlo|ttir|ttnn|vhlo)\.([\w.]+)', line)
            if op and line.lstrip().startswith("%"):
                records.append(
                    {
                        "file": str(path.relative_to(run)),
                        "line": number,
                        "operation": f"{op[1]}.{op[2]}",
                        "nodes": origins(line),
                        "relu_config": "activation = <op_type = relu>" in line,
                    }
                )
    return records


def parse_device(message, cache):
    # In this TT-Metal revision, field 4 is the cache flag, field 5 the call ID.
    # Never interpret older four-field short records as the current schema.
    header, sep, body = message.partition(" ->\n")
    fields = header.split(":", 1)[1].rsplit(",", 4)
    if len(fields) != 5:
        raise ValueError("unsupported TT device message field count")
    name, program, device, hit, call = (s.strip() for s in fields)
    if hit.lower() not in {"0", "1", "true", "false"}:
        raise ValueError("invalid program_cache_hit")
    program, device, call = int(program), int(device), int(call)
    key = device, program
    if sep:
        data = json.loads(body)
        if not isinstance(data, dict) or (
            data.get("global_call_count"),
            data.get("device_id"),
            data.get("op_hash"),
        ) != (call, device, program):
            raise ValueError("inconsistent TT device message identifiers")
        cache[key] = {
            field: data.get(field)
            for field in (
                "kernel_info",
                "attributes",
                "core_count",
                "input_tensors",
                "optional_input_tensors",
                "output_tensors",
            )
        }
    return {
        "operation": name.strip('"'),
        "dispatch_id": call,
        "device": device,
        "program_hash": str(program),
        "program_cache_hit": hit.lower() in {"1", "true"},
        **cache.get(key, {}),
        "cached_metadata": not sep,
    }


def tracy_messages(path):
    """Pair TTNN operations with the enclosing location as in TTRT, within step boundaries."""
    cache = {}
    step = phase = None
    aten = None
    location = ""
    events, runtime = [], []
    with path.open(newline="") as stream:
        rows = csv.reader(stream, delimiter=";", quotechar="`")
        if next(rows, None) != ["MessageName", "total_ns"]:
            raise ValueError("Unsupported Tracy message CSV header")
        for row in rows:
            if not row:
                continue
            message = ";".join(row[:-1]) if len(row) > 1 else row[0]
            if message.startswith("TTP_STEP:"):
                _, number, phase = message.split(":")
                step, location = int(number), ""
                aten = None
            elif message == "TTP_END":
                step = phase = None
                aten = None
                location = ""
            elif message.startswith("TTP_ATEN:"):
                node = message.removeprefix("TTP_ATEN:")
                aten = node if node.startswith(f"{phase}_{step}:op_") else None
                location = ""
            elif message == "TTP_ATEN_END":
                aten = None
                location = ""
            elif message.startswith("MLIR_OP_LOCATION;"):
                location = message.partition(";")[2]
                runtime.append(
                    {
                        "step": step,
                        "phase": phase,
                        "location": location,
                        "nodes": markers(location),
                        "csv_line": rows.line_num,
                    }
                )
            elif message.startswith(("TT_DNN_DEVICE_OP:", "TT_METAL_DEVICE_OP:")):
                event = {
                    "step": step,
                    "phase": phase,
                    "csv_line": rows.line_num,
                    "location": location,
                    "nodes": [aten] if aten else markers(location),
                    "runtime_index": len(runtime) - 1 if location else None,
                }
                try:
                    event.update(parse_device(message, cache))
                    event["tracy_ns"] = int(row[-1])
                except (ValueError, KeyError, IndexError) as error:
                    event.update(reason=str(error), operation="malformed record", nodes=[])
                events.append(event)
    return events, runtime


def associate(run_id, events, nodes):
    links = []
    for i, event in enumerate(events):
        event["id"] = f"{run_id}:{i}"
        ids = event.pop("nodes")
        sources = [nodes[n] for n in dict.fromkeys(ids) if n in nodes]
        if event.get("reason") or event["step"] is None:
            event.setdefault("reason", "outside a recorded phase")
            sources = []
        elif any(n.split(":")[0].removeprefix("tt_").split("_")[0] != event["phase"] for n in ids):
            event["reason"] = "graph and execution phase differ"
            sources = []
        elif any(name not in nodes for name in ids):
            event["reason"] = "unknown graph marker"
            sources = []
        elif sources and all(s["target"] == "tt.mark_argument_attributes" for s in sources):
            event["attribution"] = "compiler_generated"
            continue
        if not sources or not all(s["module"] for s in sources):
            event["attribution"] = "unresolved"
            event.setdefault("reason", "no source marker" if not ids else "missing module origin")
            continue
        event["attribution"] = "source"
        for node in sources:
            links.append(
                {
                    "event_id": event["id"],
                    "node_id": node["id"],
                    "fx_id": node["fx"],
                    "module": node["module"],
                    "forward": node["forward"],
                    "role": node["role"],
                }
            )
    return links


def _mock_dispatch(event, meshes):
    # Short records can inherit another mesh's tensors via the program cache.
    if event.get("cached_metadata"):
        return False
    ids = set()
    for key in ("input_tensors", "optional_input_tensors", "output_tensors"):
        for tensor in event.get(key) or ():
            storage = tensor.get("storage_type") if isinstance(tensor, dict) else None
            if isinstance(storage, dict) and "device_id" in storage:
                ids.add(storage["device_id"])
    return bool(ids) and ids <= meshes


def separate_mock_dispatches(run, cfg, events, links):
    """Keep raw event IDs stable when reading both old reports and new captures."""
    if cfg["backend"] != "ttsim":
        return []
    log = read_worker_log(run)
    refresh_failure(cfg, log)
    meshes = log.mock_meshes or set(cfg.get("mock_meshes", []))
    if not meshes:
        return []
    cfg["mock_meshes"] = sorted(meshes)
    mock = [e for e in events if _mock_dispatch(e, meshes)]
    if mock:
        excluded = {e["id"] for e in mock}
        events[:] = [e for e in events if e["id"] not in excluded]
        links[:] = [a for a in links if a["event_id"] not in excluded]
        cfg.update(
            mock_dispatches=len(mock),
            events=len(events),
            attribution=dict(Counter(e["attribution"] for e in events)),
        )
    return mock


def read_trace(run, cfg, *, mock_events=None):
    from .artifacts import READABLE_FORMATS

    if cfg.get("format") not in READABLE_FORMATS:
        raise ValueError("Unsupported run format")
    events, runtime = [], []
    if cfg["backend"] == "cpu":
        path = run / "traces/cpu.jsonl"
        if path.is_file():
            for line in path.read_text().splitlines():
                event = json.loads(line)
                event["nodes"] = [event.pop("node")]
                events.append(event)
    elif (run / "traces/messages.csv").is_file():
        events, runtime = tracy_messages(run / "traces/messages.csv")
    nodes = graph_nodes(run)
    links = associate(cfg["run_id"], events, nodes)
    mock = separate_mock_dispatches(run, cfg, events, links)
    if mock_events is not None:
        mock_events.extend(mock)
    return events, runtime, links, nodes
