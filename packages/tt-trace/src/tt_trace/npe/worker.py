"""Native estimator entry point, launched in an isolated subprocess for one dispatch."""

import sys


def main(lib, cycles):
    sys.path.insert(0, lib)
    import tt_npe_pybind as npe

    cfg = npe.Config()
    cfg.device_name = "blackhole"
    cfg.soc_descriptor_file = "soc_descriptor.yaml"
    cfg.workload_json_filepath = "trace.json"
    cfg.workload_is_noc_trace = True
    cfg.congestion_model_name = "fast"
    cfg.cycles_per_timestep = int(cycles)
    cfg.estimate_cong_impact = False
    cfg.emit_timeline_file = True
    cfg.timeline_filepath = "native.json"
    cfg.timeline_split_threshold_timesteps = 2**31 - 1
    workload = npe.createWorkloadFromJSON(cfg.workload_json_filepath, cfg.device_name, True)
    if workload is None:
        raise SystemExit("TT-NPE could not load the trace")
    # The default statistics window ends 20 ticks before the last record. NPE
    # tests latency-adjusted issue times against it, then truncates the timeline.
    # Include every issue through NPE's own cycle limit. This is a selection
    # bound only: discard all upstream aggregate statistics using that duration.
    workload.setGoldenResultCycles({0: (0, 50_000_000_000)})
    result = npe.InitAPI(cfg).runNPE(workload)
    if not isinstance(result, npe.Stats):
        raise SystemExit(f"TT-NPE failed: {result}")


if __name__ == "__main__":
    main(*sys.argv[1:])
