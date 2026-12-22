Seeds: [0, 1, 2]

| Variant | In-dist, K=16 | Best OOD | Stop on convergence: OOD acc | loops at gap 1 -> 24 | capped at 64 | State change, loop 16 | Compute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P1 Retrofit (published) | 32.6 (15-48) | 11.9 (7-22) | - | - | - | 6.8e-02 | 0.8M |
| P1c Retrofit + convergence term | 0.0 (0-0) | 2.3 (1-3) | 0.0 (0-0) | 64.0 -> 64.0 | 100% | 1.3e-01 | 1.4M |
| P1+ Better retrofit | 7.5 (0-21) | 1.9 (1-4) | 0.1 (0-0) | 64.0 -> 64.0 | 100% | 7.7e-02 | 1.8M |
| P3 Mid-training (published) | 79.7 (46-100) | 24.1 (21-26) | - | - | - | 6.6e-02 | 1.3M |
| P3c Mid-training + convergence term | 74.1 (53-95) | 22.6 (21-24) | 0.0 (0-0) | 64.0 -> 64.0 | 100% | 6.5e-02 | 3.0M |
| P2 Random depth (published) | 100.0 (100-100) | 68.2 (60-75) | 57.5 (51-65) | 8.5 -> 32.7 | 0% | 6.1e-06 | 2.6M |
| P2j Random depth, implicit gradient | 100.0 (100-100) | 62.8 (58-66) | 63.7 (58-67) | 13.5 -> 37.0 | 0% | 3.4e-04 | 3.2M |

P2 Random depth (published): several attempts at K=12, OOD exact accuracy (mean over seeds)
  N= 1: majority vote  62.0% | most-converged attempt  62.0%
  N= 4: majority vote  62.0% | most-converged attempt  61.7%
  N=16: majority vote  61.8% | most-converged attempt  61.3%

P2j Random depth, implicit gradient: several attempts at K=12, OOD exact accuracy (mean over seeds)
  N= 1: majority vote  50.4% | most-converged attempt  50.4%
  N= 4: majority vote  52.8% | most-converged attempt  51.1%
  N=16: majority vote  53.1% | most-converged attempt  51.8%

P2j solve to tolerance (whole batch), mean over seeds:
  gap  1: plain  13.0 it, 100.0% | Anderson  10.7 it, 100.0%
  gap  2: plain  13.0 it, 100.0% | Anderson  11.0 it, 100.0%
  gap  4: plain  13.7 it, 100.0% | Anderson  13.0 it, 100.0%
  gap  6: plain  15.7 it, 100.0% | Anderson  16.3 it, 100.0%
  gap  8: plain  18.3 it, 100.0% | Anderson  19.3 it, 100.0%
  gap 10: plain  21.3 it,  94.1% | Anderson  23.0 it, 100.0%
  gap 12: plain  24.3 it,  73.9% | Anderson  27.3 it,  73.8%
  gap 16: plain  31.3 it,  54.6% | Anderson  41.7 it,  54.6%
  gap 20: plain  40.0 it,  50.2% | Anderson  56.0 it,  49.9%
  gap 24: plain  46.0 it,  37.8% | Anderson  60.0 it,  37.8%
  learned damping a: [0.577, 0.561, 0.573]

Saved results\next_level/next_level_summary.png and next_level_summary.json
