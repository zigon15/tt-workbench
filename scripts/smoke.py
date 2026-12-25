#!/usr/bin/env python3
"""Verify an actual synchronised TT-XLA addition on the local simulator."""

import os


def main():
    if not os.environ.get("TT_METAL_SIMULATOR"):
        raise SystemExit("Use tt-profile smoke to configure the simulator")
    import torch
    import torch_xla
    import torch_xla.runtime as xr

    xr.set_device_type("TT")
    device = torch_xla.device()
    if xr.device_type() != "TT" or device.type != "xla":
        raise RuntimeError(f"Unexpected device: {device} / {xr.device_type()}")
    host = torch.ones(32, 32, dtype=torch.bfloat16)
    x = host.to(device)
    y = x + x
    torch_xla.sync(wait=True)
    torch.testing.assert_close(y.cpu(), host + host, rtol=0, atol=0)
    print("Blackhole TT-Sim: 32x32 addition passed")


if __name__ == "__main__":
    main()
