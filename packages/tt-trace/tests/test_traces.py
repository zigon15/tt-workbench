import json

import pytest

from tt_trace.traces import associate, lowering, read_trace, tracy_messages


def test_exclude_only_confirmed_mock_mesh_dispatches(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "traces").mkdir()
    log = tmp_path / "logs/worker.log"
    log.write_text(
        "Enabling program cache on MeshDevice 1\n"
        "Skipping host-side CQ initialization for mock devices\n"
        "Disabling and clearing program cache on MeshDevice 42\n"
        "Skipping fabric teardown for mock/emule devices\n"
        "Disabling and clearing program cache on MeshDevice 1\n"
    )
    raw = tmp_path / "traces/messages.csv"
    rows = ["MessageName;total_ns", "TTP_STEP:0:forward;10"]
    for call, meshes in enumerate([(42,), (1,), (1, 42), ()], 1):
        data = {
            "global_call_count": call,
            "op_hash": call,
            "device_id": 0,
            "output_tensors": [{"storage_type": {"device_id": m}} for m in meshes],
        }
        rows.append(f'`TT_DNN_DEVICE_OP: "Op", {call}, 0, false, {call} ->\n{json.dumps(data)}`;12')
    rows.append('`TT_DNN_DEVICE_OP: "Op", 1, 0, true, 5`;15')
    raw.write_text("\n".join(rows))
    cfg = {"backend": "ttsim", "run_id": "test", "format": 1}
    mock = []
    events, _, _, _ = read_trace(tmp_path, cfg, mock_events=mock)
    assert [e["id"] for e in mock] == ["test:0"]
    assert [e["dispatch_id"] for e in events] == [2, 3, 4, 5]
    assert cfg["mock_dispatches"] == 1 and cfg["events"] == 4
    assert cfg["attribution"] == {"unresolved": 4}
    log.unlink()
    events, _, _, _ = read_trace(tmp_path, {"backend": "ttsim", "run_id": "test", "format": 1})
    assert len(events) == 5


def test_real_message_format_and_uncertainty(tmp_path):
    path = tmp_path / "messages.csv"
    # Same program, different calls and modules. A fused location counts once.
    path.write_text(
        "MessageName;total_ns\n"
        "TTP_STEP:0:forward;10\n"
        'MLIR_OP_LOCATION;loc("TTPFX_tt_forward__a_END|");11\n'
        '`TT_DNN_DEVICE_OP: "Matmul", 12, 0, false, 1024 ->\n'
        '{"device_id":0,"op_hash":12,"global_call_count":1024,"kernel_info":{"name":"a"}}`;12\n'
        "TTP_END;13\nTTP_STEP:1:forward;14\n"
        'MLIR_OP_LOCATION;loc("TTPFX_tt_forward__b_END|");15\n'
        '`TT_DNN_DEVICE_OP: "Matmul", 12, 0, true, 2048`;16\n'
        'MLIR_OP_LOCATION;loc(fused["TTPFX_tt_forward__a_END|","TTPFX_tt_forward__b_END|"]);17\n'
        '`TT_DNN_DEVICE_OP: "Matmul", 12, 0, true, 3072`;18\n'
        "MLIR_OP_LOCATION;loc(unknown);19\n"
        '`TT_DNN_DEVICE_OP: "Copy", 99, 0, true, 4096`;20\n'
        '`TT_DNN_DEVICE_OP: "Old", 12, 0, 5120`;21\n'
        '`TT_DNN_DEVICE_OP: "Broken", 12, 0, false, 6144 ->\n{}`;22\n'
    )
    events, locations = tracy_messages(path)
    assert len(events) == 6 and len(locations) == 4
    nodes = {}
    for key in ("a", "b"):
        name = "tt_forward:" + key
        nodes[name] = {
            "id": name,
            "target": "mm",
            "module": key,
            "forward": None,
            "role": None,
            "fx": f"fx:{key}",
        }
    links = associate("run", events, nodes)
    assert [l["module"] for l in links] == ["a", "b", "a", "b"]
    assert links[2]["event_id"] == links[3]["event_id"]
    assert events[1]["program_cache_hit"] is True
    assert events[1]["dispatch_id"] == 2048
    assert events[1]["kernel_info"] == events[0]["kernel_info"]
    assert events[0]["step"] != events[1]["step"]
    assert all(e["attribution"] == "unresolved" and e["reason"] for e in events[3:])
    path.write_text("unknown;schema\n")
    with pytest.raises(ValueError):
        tracy_messages(path)


def test_lowering_uses_per_file_location_aliases(tmp_path):
    folder = tmp_path / "graphs/irs"
    folder.mkdir(parents=True)
    (folder / "ttnn.mlir").write_text(
        '%7 = "ttnn.matmul"(%0, %1) loc(#loc2)\n'
        '#loc1 = loc("TTPFX_tt_backward__mm_END|")\n'
        '#loc2 = loc(fused[#loc1, "TTPFX_tt_backward__mm_1_END|"])\n'
    )
    (row,) = lowering(tmp_path)
    assert row["operation"] == "ttnn.matmul"
    assert row["nodes"] == ["tt_backward:mm", "tt_backward:mm_1"]
