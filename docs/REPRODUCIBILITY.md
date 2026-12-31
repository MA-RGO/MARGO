# Reproduction status

The current publication update separates manuscript evidence from the recovered implementation through explicit provenance.

| Artifact | Available evidence |
|---|---|
| Reported results | Tables in the full manuscript, summary CSVs and original table extracts |
| Fine-tuning DRL | Ten author-reported values, with unverified training protocol and no recovered raw logs |
| Local source | Python files copied from the local mrlco-scratch checkout, with SHA-256 hashes in source-manifest.json |
| Final CRANE training source | Correspondence to the recovered source remains unverified |
| Final checkpoint | Not included. Historical checkpoint files elsewhere in the repository are not identified as this checkpoint. |
| Final raw logs | Not recovered for this update |
| Training environment | Historical TF1 instructions available. No verified environment lock for the final run. |
| Server recovery | An SSH attempt to the configured training host failed authentication. No server files were obtained. |

The recovered graph encoder describes IBM Graph2Seq integration. Its presence does not verify that it is the final manuscript's CRANE encoder. Likewise, recovered adaptation variants do not establish that the final incumbent-imitation update is available in this snapshot. A reader should not expect running the current training entry point to reproduce the paper tables.

Before claiming complete reproduction, recover the final launcher, configuration, code revision, checkpoint and evaluation logs. Compare each reported table with the logs, including seed counts, graph IDs, sampling settings and evaluation budgets. The five test workloads also participated in checkpoint selection, which must remain explicit.

No checkpoints, archives, private conversation files, personal documents, downloaded reference papers or cache directories were added in this update. Existing repository history and historical tracked files were preserved.

## Validation

The recovered channel and energy suite passed all 13 tests in test_channel_100m.py, test_energy_joules.py and test_mec_interference.py. The run used Python 3.14 on the publication workstation. Tests include lightweight dependency stubs and do not exercise TensorFlow training. Parser deprecation warnings were present. The exported CSVs were checked for row counts and the reported 638.49-second MARGO mean. Source files match the hashes in source-manifest.json. The paper PDFs and LaTeX were previously rebuilt and visually checked.
