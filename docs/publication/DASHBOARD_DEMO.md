# Dashboard demonstration guide

![Actual historical replay at 91.2 hours, batch 26](figures/dashboard-historical-replay.webp)

The supplied local screenshot is historical replay-26 (normal recipe batch), at 91.2 h. Primary and AND states are normal at that displayed time, 0/3 votes. This is a real screenshot, not illustrative model output, and is not a performance claim for the independent cohort.

See [Reproducibility](REPRODUCIBILITY.md) to launch the dashboard with local Phase 6 artifacts. Explain to viewers that it replays causal saved scores; it is not a live control system. Suggested 90-second walkthrough:

1. Select replay-26; show current time, primary status, independent confirmation and three votes, and the reference trajectory.
2. Select replay-91; move from pre-event to an observed alert time, point out the unchanged thresholds and separate primary/confirmation outputs. Do not imply every spike is a fault.
3. Open Diagnostics and Alarm history at a detected transition. Explain attribution as a clue, not proof.
4. Select independent-01 and an available faulty batch; contrast event detection with normal-strategy alert burden. Show the Independent validation report tab, including failed gates.
5. Reveal the end of a complete replay and show retrospective PCA; describe its false-positive limitation.

Only the one supplied screenshot exists in this publication package. For richer documentation, locally capture actual screenshots at these steps and add meaningful alt text, run identity and caption. Review source rights and remove confidential/local machine identifiers before committing. Never fabricate scores, charts or screenshots, and do not publish raw exported trajectories without permission.
