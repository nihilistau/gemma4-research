| model                          |       size |     params | backend    | ngl |  n_cpu_moe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | --------------: | -------------------: |
| gemma4 26B.A4B Q4_K - Medium   |  15.63 GiB |    25.23 B | CUDA       |  99 |         14 |           pp512 |       373.08 ± 26.84 |
| gemma4 26B.A4B Q4_K - Medium   |  15.63 GiB |    25.23 B | CUDA       |  99 |         14 |           tg128 |         37.84 ± 0.68 |
| gemma4 26B.A4B Q4_K - Medium   |  15.63 GiB |    25.23 B | CUDA       |  99 |         30 |           pp512 |       205.52 ± 12.22 |
| gemma4 26B.A4B Q4_K - Medium   |  15.63 GiB |    25.23 B | CUDA       |  99 |         30 |           tg128 |         19.85 ± 2.17 |

build: 39febd2ad (11963)
