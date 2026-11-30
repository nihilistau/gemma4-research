# A07b — three-way contrast (50 prompts)

Regression nospan == b0 (exact): offp 50/50

| set | b0 mean lp | dlp b1 | dlp b2 | dlp b3 | dent b2 |
|---|---|---|---|---|---|
| real on-persona | -2.584 | -0.008 [-0.026, +0.011] | -0.022 [-0.052, +0.009] | -0.037 [-0.075, +0.001] | +0.028 [+0.021, +0.034] |
| persona-flavoured, wrong voice | -2.550 | -0.003 [-0.021, +0.014] | -0.010 [-0.036, +0.017] | -0.021 [-0.051, +0.009] | -0.000 [-0.010, +0.010] |
| neutral control | -2.361 | -0.047 [-0.079, -0.013] | -0.103 [-0.151, -0.049] | -0.132 [-0.201, -0.057] | +0.048 [+0.035, +0.062] |

Paired gaps in dlp (positive = the first set is protected relative to the second):

| gap | b1 | b2 | b3 |
|---|---|---|---|
| persona - offp | -0.005 [-0.027, +0.018] | -0.012 [-0.054, +0.030] | -0.016 [-0.067, +0.037] |
| offp - neutral | +0.044 [+0.011, +0.079] | +0.093 [+0.037, +0.147] | +0.111 [+0.038, +0.184] |
| persona - neutral | +0.040 [-0.003, +0.078] | +0.081 [+0.014, +0.147] | +0.095 [+0.003, +0.183] |

Per-token dlp at b2, split by whether the token is a persona-file word (pooled tokens; mean, 95% CI over prompts):

| set | share of reply tokens in persona vocab | dlp persona-vocab tokens | dlp other tokens |
|---|---|---|---|
| real on-persona | 0.15 | -0.069 [-0.137, +0.008] | -0.011 [-0.044, +0.023] |
| persona-flavoured, wrong voice | 0.28 | +0.039 [-0.004, +0.082] | -0.027 [-0.055, +0.000] |
| neutral control | 0.12 | -0.310 [-0.407, -0.210] | -0.076 [-0.126, -0.024] |
