import csv
import json
from io import StringIO
from zipfile import ZipFile

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from tt_explorer.analysis.data import Run
from tt_explorer.exports.performance import export_run
from tt_explorer.views.op_path import PathCard, path_rows


@pytest.mark.parametrize("filtered", [False, True])
def test_crank_eager_path(trace, viewer, tmp_path, filtered):
    manifest = trace / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta.update(frontend="crank", execution="eager")
    manifest.write_text(json.dumps(meta))
    graph = trace / "graphs/tt_forward.json"
    node = json.loads(graph.read_text())["nodes"][0]
    graph.unlink()
    node["id"] = "forward_0:op_0"
    (trace / "graphs/forward_0.json").write_text(json.dumps({"nodes": [node]}))
    links = trace / "reports/associations.json"
    links.write_text(json.dumps([{**json.loads(links.read_text())[0], "node_id": node["id"]}]))
    viewer.refresh(trace)
    run = viewer.run
    stages = run.stages(0)
    assert [s.name for s in stages] == ["PyTorch", "ATen", "TT-Metal"]
    assert "aten.mm.default" in stages[1].documents[0].read(trace)
    path = tmp_path / "eager.zip"
    export_run(run, path, [0] if filtered else None)
    with ZipFile(path) as archive:
        records = list(csv.DictReader(StringIO(archive.read("op_path.csv").decode())))
        data = json.loads(archive.read("report.json"))["op_path"]
    assert "ATen" in str(data) and "TT-XLA" not in str(data)
    for record, row in zip(records, data, strict=True):
        assert json.loads(record.pop("event_ids")) == row["event_ids"]
        assert record == {k: str(v) for k, v in row.items() if k != "event_ids"}


@pytest.mark.parametrize("filtered", [False, True])
def test_model_paths_and_exports(trace, viewer, tmp_path, filtered):
    events = trace / "reports/events.json"
    links = trace / "reports/associations.json"
    graph = trace / "graphs/tt_forward.json"
    first, last = json.loads(events.read_text())
    node = json.loads(graph.read_text())["nodes"][0]
    modules = ["conv1", "relu", "conv1", "conv2"]
    nodes = {m: dict(node, id=f"tt_forward:{m}", name=m, module=m) for m in modules}
    graph.write_text(json.dumps({"nodes": list(nodes.values())}))
    calls = [dict(first, id=f"op{i}", dispatch_id=20 + i) for i in range(len(modules))]
    calls[0]["kernel_info"] = {
        "compute_kernels": [{"source": "compute.cpp"}],
        "datamovement_kernels": [{"source": "reader.cpp"}],
    }
    setup = dict(first, id="setup", attribution="compiler_generated")
    events.write_text(json.dumps([setup, *calls, last]))
    links.write_text(
        json.dumps(
            [
                {"event_id": call["id"], "node_id": nodes[m]["id"], "module": m}
                for call, m in zip(calls, modules)
            ]
        )
    )
    viewer.refresh(trace)
    viewer.tabs.arrange("columns")
    pane = viewer.tabs.visible("path")[0]
    assert pane.scope.currentData() == "model"
    if filtered:
        viewer.layer.setCurrentIndex(viewer.layer.findData("conv1"))
    pipeline = pane.pipeline
    pipeline.set_stage("Kernels", False)
    pipeline.set_stage("TT-XLA", False)
    path = tmp_path / "paths.zip"
    export_run(viewer.run, path, viewer.indices if filtered else None)
    with ZipFile(path) as archive:
        data = json.loads(archive.read("report.json"))["op_path"]
        records = list(csv.DictReader(StringIO(archive.read("op_path.csv").decode())))
    for record, row in zip(records, data, strict=True):
        assert json.loads(record.pop("event_ids")) == row["event_ids"]
        assert record == {k: str(v) for k, v in row.items() if k != "event_ids"}

    for mode in ("layered", "flame", "timeline"):
        pane.path_mode.setCurrentIndex(pane.path_mode.findData(mode))
        rows = pipeline.rows
        assert list(rows)[:3] == ["Model", "Pass", "PyTorch"]
        assert rows["Model"][0].stage.title == "cnn"
        assert rows["Model"][0].indices == pipeline.order
        assert [b.stage.title for b in rows["Pass"]] == (
            ["Step 0 · Forward"] if filtered else ["Step 0 · Forward", "Step 1 · Backward"]
        )
        titles = [b.stage.title for b in rows["PyTorch"]]
        if filtered:
            assert pipeline.order == [1, 3]
            assert [b.indices for b in rows["PyTorch"]] == [[1, 3]]
        elif mode == "timeline":
            assert pipeline.order == list(range(6))
            assert titles == ["Compiler Generated", *modules, "Unresolved"]
        else:
            assert pipeline.order == [1, 3, 2, 4, 0, 5]
            assert titles == ["conv1", "relu", "conv2", "Compiler Generated", "Unresolved"]
        plotted = [(name, b) for name, blocks in rows.items() for b in blocks]
        exported = [r for r in data if r["mode"] == mode]
        for (name, block), row in zip(plotted, exported, strict=True):
            assert (row["row"], row["stage"]) == (name, block.stage.name)
            assert (row["title"], row["detail"]) == (block.stage.title, block.stage.detail)
            assert row["event_ids"] == [viewer.run.events[i]["id"] for i in block.indices]
            assert row["calls"] == len(block.indices)
            if name == "Kernels":
                assert row["width"] == 0.5 and row["start"] in (0, 0.5)
            else:
                assert (row["start"], row["width"]) == (block.start, len(block.indices))
        pipeline.activate(rows["Pass"][0], 0)
        assert pipeline.highlight == set(rows["Pass"][0].indices)
        layer = next(b for b in rows["PyTorch"] if b.stage.title == "conv1")
        pipeline.activate(layer, 0)
        assert pipeline.highlight == {1, 3}


def test_layer_expansion_and_shared_selection(trace, viewer, app):
    event_file = trace / "reports/events.json"
    events = json.loads(event_file.read_text())
    events[0]["kernel_info"] = {
        "compute_kernels": [{"source": "mm.cpp"}],
        "datamovement_kernels": [{"source": "reader.cpp"}, {"source": "writer.cpp"}],
    }
    events.insert(
        0, dict(events[0], id="layout", dispatch_id=10, operation="Tilize", kernel_info={})
    )
    event_file.write_text(json.dumps(events))
    link_file = trace / "reports/associations.json"
    links = json.loads(link_file.read_text())
    link_file.write_text(json.dumps([dict(links[0], event_id="layout"), *links]))
    w = viewer
    w.refresh(trace)
    _, model = path_rows(w.run, range(3), 1, "model", "layered")
    assert [block.stage.title for block in model["PyTorch"]] == ["conv1", "Unresolved"]
    assert path_rows(w.run, range(3), 1, "operation", "layered")[0] == [1]
    w.tabs.arrange("grid")
    app.processEvents()
    assert w.tabs.views == ["path", "chip", "graph", "source"]
    path, chip, graph, source = (p.area.widget() for p in w.tabs.panes)
    pipeline = path.pipeline
    assert pipeline.scope == "model" and pipeline.order == [0, 1, 2]
    path.scope.setCurrentIndex(path.scope.findData("layer"))
    calls = pipeline.rows["TT-Metal"]
    assert [c.stage.title for c in calls] == ["Tilize", "Matmul"]
    assert [pipeline.rows[k][0].stage.title for k in ("Compute", "Data", "Data 2")] == [
        "mm",
        "reader",
        "writer",
    ]
    assert pipeline.current == 1
    card = next(
        item
        for item in pipeline.scene().items()
        if isinstance(item, PathCard) and item.block is calls[0]
    )
    pos = pipeline.mapFromScene(card.sceneBoundingRect().center())
    QTest.mouseClick(pipeline.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    app.processEvents()
    assert w.operations_panel.ops.currentRow() == w.history_panel.timeline.current == 0
    assert chip.chip_map.group is None
    assert any(getattr(item, "active", False) for item in graph.graph.scene().items())
    pipeline.activate(pipeline.rows["Data"][0], 0)
    assert w.history_panel.timeline.current == 1 and chip.chip_map.group is not None
    assert "reader.cpp" in source.filename.text()
    path.scope.setCurrentIndex(path.scope.findData("model"))
    assert len(pipeline.rows["PyTorch"]) == 2
    path.path_mode.setCurrentIndex(path.path_mode.findData("flame"))
    assert len(pipeline.rows["Kernels"]) == 3
    path.path_mode.setCurrentIndex(path.path_mode.findData("timeline"))
    assert pipeline.order == [0, 1, 2]


def test_runtime_mapping_and_fallback(trace):
    location = 'loc("same layer")'
    runtime = [
        {"step": 0, "phase": "forward", "location": location},
        {"step": 0, "phase": "forward", "location": location},
    ]
    (trace / "reports/runtime.json").write_text(json.dumps(runtime))
    log = trace / "logs/runtime.log"
    log.parent.mkdir()
    lines = [
        f'Executing operation: %1 = "ttnn.permute"() {location}\n',
        f'Executing operation: %2 = "ttnn.conv2d"() {location}\n',
    ]
    log.write_text("".join(lines))
    event = json.loads((trace / "reports/events.json").read_text())[0]
    records = [
        dict(event, **runtime[index], runtime_index=index, operation=name, id=f"e{i}")
        for i, (index, name) in enumerate(((0, "Permute"), (1, "Tilize"), (1, "Matmul")))
    ]
    (trace / "reports/events.json").write_text(json.dumps(records))
    link = json.loads((trace / "reports/associations.json").read_text())[0]
    (trace / "reports/associations.json").write_text(
        json.dumps([dict(link, event_id=e["id"]) for e in records])
    )
    run = Run(trace)
    for mode in ("layered", "flame", "timeline"):
        order, rows = path_rows(run, [0, 1, 2], 2, "layer", mode)
        assert order == [0, 1, 2]
        assert [(b.stage.title, b.indices) for b in rows["TT-NN"]] == [
            ("ttnn.permute", [0]),
            ("ttnn.conv2d", [1, 2]),
        ]
    log.write_text(lines[1])
    _, rows = path_rows(Run(trace), [0, 1, 2], 1, "layer", "layered")
    assert "TT-NN" not in rows
    assert [b.indices for b in rows["Runtime"]] == [[0], [1, 2]]
