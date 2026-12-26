"""Blackhole TT-Sim slow dispatch: publish host completion after profiling."""

import hashlib
from pathlib import Path
from textwrap import indent

BRISC = Path("tt_metal/hw/firmware/src/tt-1xx/brisc.cc")
BRISC_SHA256 = "85be323a102c0398c7b986a25f76a80b9b61cdb72f0d324dd127aff0b5365d25"

# The BRISC-FW scope destructor drains all five RISC buffers. Once the host sees
# RUN_MSG_DONE it can reset their lengths, even between the two volatile reads
# in finish_profiler(). Keep the device dispatcher and reset paths unchanged.
_DONE = """            uint32_t go_message_index = mailboxes->go_message_index;
            mailboxes->go_messages[go_message_index].signal = RUN_MSG_DONE;
            DEVICE_PRINT_KERNEL_FINISHED();

"""
_DEVICE = "            if (launch_msg_address->kernel_config.mode == DISPATCH_MODE_DEV) {"
_END = """            }
        }
    }

    return 0;"""


def prepare_firmware(run, cfg, metal):
    source = metal / BRISC
    if not source.is_file():
        return
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != BRISC_SHA256:
        return
    text = data.decode()
    if any(text.count(marker) != 1 for marker in (_DONE, _DEVICE, _END)):
        raise ValueError("Unexpected BRISC completion sequence")
    text = text.replace(_DONE, "").replace(_DEVICE, _DEVICE + "\n" + indent(_DONE.rstrip(), "    "))
    text = text.replace(
        _END,
        """                continue;
            }
        }
        // Host dispatch: the BRISC-FW scope has finished flushing the profiler.
        mailboxes->go_messages[mailboxes->go_message_index].signal = RUN_MSG_DONE;
        DEVICE_PRINT_KERNEL_FINISHED();
    }

    return 0;""",
    )
    (run / "inputs" / BRISC.name).write_text(text)
    cfg["noc_firmware"] = {
        "source": BRISC.name,
        "original_sha256": BRISC_SHA256,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
