# A07 summary (50 prompt pairs)

Regression: nospan == beta 0 (per-token, exact) on 99/100 scored replies.

| set | metric | b0 | b1 | b2 | b3 |
|---|---|---|---|---|---|
| persona | mean lp | -2.5837 | -2.5912 | -2.6054 | -2.6206 |
| persona | mean ent | 0.6554 | 0.6697 | 0.6831 | 0.6976 |
| neutral | mean lp | -2.3609 | -2.4083 | -2.4635 | -2.4931 |
| neutral | mean ent | 0.6930 | 0.7193 | 0.7414 | 0.7649 |

Paired change vs beta 0 (mean over items, 95% bootstrap CI):

| set | metric | b1 | b2 | b3 |
|---|---|---|---|---|
| persona | dlp | -0.0075 [-0.0259, +0.0107] | -0.0217 [-0.0516, +0.0093] | -0.0368 [-0.0753, +0.0009] |
| persona | dent | +0.0143 [+0.0104, +0.0185] | +0.0276 [+0.0213, +0.0341] | +0.0421 [+0.0337, +0.0510] |
| neutral | dlp | -0.0474 [-0.0783, -0.0133] | -0.1026 [-0.1520, -0.0499] | -0.1322 [-0.2046, -0.0547] |
| neutral | dent | +0.0263 [+0.0165, +0.0367] | +0.0483 [+0.0338, +0.0621] | +0.0719 [+0.0552, +0.0881] |

Difference-in-differences, persona minus control (steering signal):

| metric | b1 | b2 | b3 |
|---|---|---|---|
| dlp | +0.0399 [-0.0028, +0.0792] | +0.0809 [+0.0128, +0.1450] | +0.0953 [+0.0017, +0.1840] |
| dent | -0.0120 [-0.0219, -0.0020] | -0.0207 [-0.0344, -0.0061] | -0.0297 [-0.0453, -0.0132] |

Share of items where the reply's log-prob rose vs beta 0:

| set | b1 | b2 | b3 |
|---|---|---|---|
| persona | 52% | 38% | 38% |
| neutral | 22% | 22% | 20% |
