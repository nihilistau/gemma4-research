| model | size GB | set | mean KLD | same top-1 % | PPL(Q)/PPL(bf16) |
|---|---|---|---|---|---|
| q4km | 16.80 | companion | 0.0356 | 92.67 | 1.050 |
| q4km | 16.80 | primer | 0.0300 | 95.92 | 1.032 |
| q4km | 16.80 | code | 0.1190 | 87.71 | 1.096 |
| q4km | 16.80 | generic | 0.0300 | 93.37 | 1.055 |
| exp-q2k | 10.94 | companion | 0.1449 | 84.80 | 1.077 |
| exp-q2k | 10.94 | primer | 0.0868 | 92.29 | 1.011 |
| exp-q2k | 10.94 | code | 0.2984 | 80.78 | 1.139 |
| exp-q2k | 10.94 | generic | 0.1116 | 86.83 | 1.071 |
| exp-iq2xxs | 9.87 | companion | 0.2096 | 81.94 | 1.010 |
| exp-iq2xxs | 9.87 | primer | 0.1307 | 90.73 | 1.010 |
| exp-iq2xxs | 9.87 | code | 0.3795 | 77.77 | 1.105 |
| exp-iq2xxs | 9.87 | generic | 0.1653 | 83.61 | 1.102 |
| exp-iq1m | 9.28 | companion | 0.3211 | 77.64 | 1.099 |
| exp-iq1m | 9.28 | primer | 0.1996 | 88.67 | 1.054 |
| exp-iq1m | 9.28 | code | 0.5121 | 74.40 | 1.177 |
| exp-iq1m | 9.28 | generic | 0.2497 | 80.14 | 1.182 |

bf16 PPL: companion 16.28, primer 4.19, code 41.01, generic 18.04
