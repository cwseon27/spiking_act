# Three-case T=4 results

10k single-episode overfit gates → independent 100k main training.
Dev 20 seeds select checkpoints; the shared evaluator runs 100 official seeds.
Decoder/head/CVAE remain ANN. All energy rows use the same actual observation dump.

| Case | Selected step | Success | xy median (mm) | mJ/forward | mJ/episode |
|---|---:|---:|---:|---:|---:|
| backbone_only | 90000 | 76.0% | 13.57 | 18.241 | 199.740 |

Energy is a 45 nm arithmetic estimate (MAC 4.6 pJ, AC 0.9 pJ), not measured GPU power.
Normalization, softmax, neuron updates, elementwise additions, memory and CVAE are excluded.
