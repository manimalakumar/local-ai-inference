# Guides and configuration

Start with the [notebook chapters](../notebooks/) and use these guides as needed.
Run installation and launch commands from the repository root.

| Task | Guide |
|---|---|
| Install prerequisites | [Setup](setup.md) |
| Configure, launch and stop experiments | [Execution guide](RUN_ALL.md) |
| Select runtime settings | [Configuration examples](config/) |
| Deploy NIM | [NIM guide](NIM_MVP4.md) |
| Explore CPU portability | [ExecuTorch guide](EXECUTORCH_MAC.md) |
| Review measured results and limitations | [Results](RESULTS.md), [validation scope](VALIDATION_STATUS.md) |
| Review generated SQL | [Review guide](SQL_REVIEW.md) |

Raw measurements and result indexes are in [experiment-tracker](../experiment-tracker/).
Earlier evidence and lineage are in its [baseline archive](../experiment-tracker/baseline/README.md).
Dependency profiles and exact CPU pins are in [requirements](../requirements/).
Local machine configurations use `docs/config/*.local.json` and are ignored by Git.
