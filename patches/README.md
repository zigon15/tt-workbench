# Workbench patches

| Series | Selection | Result |
|---|---|---|
| [Correctness fixes](fixes/README.md) | Bootstrap applies every numbered fix for each pinned repository. | Standard build |
| [Candidate fixes](candidates/README.md) | `--candidate SET` tests a proposed correctness fix. | Isolated patched build |
| [Performance experiments](performance/README.md) | `--patch SET` tests an optimisation. | Isolated patched build |
| [Precision patches](precision/README.md) | `--precision-patch SET` tests an alternative arithmetic implementation. | Isolated patched build |

From the repository root, with Python 3.9+ and Git 2.43+:

```sh
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --check
```

The second command verifies the installed source trees offline. `--no-patches`
keeps all standard fixes. Moving the original ten patches under `fixes/`
preserves the patched trees and requires no rebuild by itself.

Select trusted optional sets in application order with the
[suite flags](../docs/profile-capture.md#test-optional-patches) or one
`patches` array in a campaign. The suite builds the selection together.
Use unique names across all three optional directories.

Keep candidate fixes opt-in during validation. Once a fix has regression
coverage and passes matched tests on affected workloads, move it into
`fixes/<repo>/` and remove the optional copy. Retain old suite snapshots and
use their original base revisions to reproduce them.
