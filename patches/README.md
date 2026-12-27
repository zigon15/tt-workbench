# Workbench patches

| Series | Selection | Result |
|---|---|---|
| [Correctness fixes](fixes/README.md) | Bootstrap applies every numbered fix for each pinned repository. | Standard build |
| [Performance experiments](performance/README.md) | Choose `--patch SET` for a suite or `patches` in a campaign stage. | Isolated patched build on top of the standard build |

From the repository root, with Python 3.9+ and Git 2.43+:

```sh
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --check
```

The second command verifies the installed source trees offline. `--no-patches`
keeps all standard fixes. Moving the original ten patches under `fixes/`
preserves the patched trees and requires no rebuild by itself.

Keep candidate fixes opt-in during validation. Once a fix has regression
coverage and passes matched tests on affected workloads, move it into
`fixes/<repo>/` and remove the optional copy. Retain old suite snapshots and
use their original base revisions to reproduce them.
