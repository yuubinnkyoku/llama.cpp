# W3 validation summary (derived from w3-validation.json)

All entries below are the formal rerun under `gate.sh with --project llada --min-mem 9`.

## 128-token on/off pairs

| prompt | first EOS | off fwd | on fwd | expected fwd | off total ms | on total ms | save ms | save % | off wall ms | on wall ms | off swap kB | on swap kB | off==W2 | on==prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| math | 84 | 129 | 96 | 96 | 28584.56 | 21739.69 | 6844.87 | 23.9 | 39890 | 33820 | 54656 | 54400 | True | True |
| code | -1 | 129 | 129 | 129 | 29475.76 | 28877.97 | 597.79 | 2.0 | 40040 | 39900 | 0 | 0 | True | True |
| chat | 119 | 129 | 128 | 128 | 30188.97 | 30208.93 | -19.96 | -0.1 | 42060 | 41030 | 23680 | 0 | True | True |
| math2 | -1 | 129 | 129 | 129 | 30433.40 | 31131.88 | -698.48 | -2.3 | 42010 | 43150 | 0 | 0 | True | True |
| explain1 | -1 | 129 | 129 | 129 | 30846.46 | 31169.86 | -323.40 | -1.0 | 45110 | 45100 | 54528 | 23040 | True | True |
| dialogue2 | -1 | 129 | 129 | 129 | 31657.61 | 31481.09 | 176.52 | 0.6 | 45270 | 44190 | 0 | 0 | True | True |
| code2 | -1 | 129 | 129 | 129 | 31286.07 | 31596.13 | -310.06 | -1.0 | 46110 | 46120 | 54656 | 0 | True | True |
| knowledge1 | 72 | 129 | 96 | 96 | 32222.74 | 23912.65 | 8310.09 | 25.8 | 46280 | 37960 | 0 | 29568 | True | True |

- all checks true: True
- max swap kB: 54656

## 64-token on/off pairs

| prompt | first EOS | off fwd | on fwd | expected fwd | off total ms | on total ms | save ms | save % | off wall ms | on wall ms | off swap kB | on swap kB | off==W2 | on==prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| math | -1 | 65 | 65 | 65 | 14691.55 | 14203.58 | 487.97 | 3.3 | 27730 | 26740 | 0 | 54272 | True | True |
| chat | -1 | 65 | 65 | 65 | 14269.08 | 14106.66 | 162.42 | 1.1 | 25690 | 25720 | 0 | 0 | True | True |
| knowledge1 | -1 | 65 | 65 | 65 | 13729.03 | 14050.57 | -321.54 | -2.3 | 26640 | 28740 | 54400 | 54784 | True | True |

- all checks true: True
- max swap kB: 54784

