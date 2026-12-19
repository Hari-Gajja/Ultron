# ULTRON-CDFN Dataset Validation Report

Generated: 2026-12-19T16:56:37+0530

All counts and checks below are computed directly from the files on disk. No values are mocked.


## names

- Kind: natural_language
- Split counts: train=23595 (0.800), validation=2949 (0.100), test=2950 (0.100)
- Empty samples: 0; duplicate texts within splits: 0
- Cross-split text overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- No train/test leakage: True
- Max name length: 15 (fits context: True)

| split | samples | characters/bytes | file bytes | unknown-token rate | file SHA-256 (first 16) |
|---|---:|---:|---:|---:|---|
| train | 23595 | 145370 | 452105 | 0.000000 | `bd818e483a1ebf30` |
| validation | 2949 | 18273 | 56610 | 0.000000 | `383c8afe579a8e45` |
| test | 2950 | 18191 | 56541 | 0.000000 | `52355ac5af92d3b1` |

Top train characters: `a`:25720, `e`:14964, `n`:13536, `i`:13221, `l`:10349, `r`:9224, `y`:7135, `s`:6007, `h`:5794, `o`:5743, `m`:4961, `d`:4100


## shakespeare

- Kind: natural_language
- Split counts: train=1 (0.333), validation=1 (0.333), test=1 (0.333)
- Empty samples: 0; duplicate texts within splits: 0
- Cross-split text overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- No train/test leakage: True

| split | samples | characters/bytes | file bytes | unknown-token rate | file SHA-256 (first 16) |
|---|---:|---:|---:|---:|---|
| train | 1 | 1003854 | 1003854 | 0.000000 | `a9e24e23a1ec7774` |
| validation | 1 | 55769 | 55769 | 0.000000 | `2005a733cb87b490` |
| test | 1 | 55771 | 55771 | 0.000000 | `2762f01f8b72c92d` |

Top train characters: ` `:153275, `e`:85496, `t`:60384, `o`:59521, `a`:49718, `h`:46390, `s`:44820, `r`:44271, `n`:43817, `i`:40984, `\n`:35525, `l`:30239


## tinystories

- Kind: natural_language
- Split counts: train=10000 (0.833), validation=1000 (0.083), test=1000 (0.083)
- Empty samples: 0; duplicate texts within splits: 0
- Cross-split text overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- No train/test leakage: True

| split | samples | characters/bytes | file bytes | unknown-token rate | file SHA-256 (first 16) |
|---|---:|---:|---:|---:|---|
| train | 10000 | 8675930 | 8951669 | 0.000000 | `f9dda20064caf907` |
| validation | 1000 | 791515 | 815167 | 0.000004 | `2af901769ab543c0` |
| test | 1000 | 800561 | 823806 | 0.000000 | `238c646aed23c6fa` |

Top train characters: ` `:1647296, `e`:828161, `a`:582066, `t`:542834, `o`:451034, `h`:424471, `n`:405058, `i`:375545, `d`:373640, `s`:357950, `r`:315265, `l`:270573


## arithmetic

- Kind: synthetic
- Split counts: train=40000 (0.800), validation=5000 (0.100), test=5000 (0.100)
- OOD held-out samples: 2000
- Label verification all valid: True
- Empty samples: 0; duplicate inputs: 0; over context length: 0
- Train/validation/test input overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- Commutative/group overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0, 'train_ood': 0, 'test_ood': 0}
- No OOD leakage: True
- Task distribution (train): {'addition': 12284, 'multiplication': 12287, 'subtraction': 12235, 'division': 3194}

| split | samples | characters/bytes | file bytes | unknown-token rate | file SHA-256 (first 16) |
|---|---:|---:|---:|---:|---|
| train | 40000 | - | 3365244 | 0.000000 | `f6d2ba02043fa42b` |
| validation | 5000 | - | 420652 | 0.000000 | `4e432b12a0a43a50` |
| test | 5000 | - | 420549 | 0.000000 | `c5ffb55c78ddb9d4` |
| ood | 2000 | - | 172818 | 0.000000 | `edec3f3504d476c5` |

Top train characters: `=`:40000, `1`:36551, `2`:34597, `4`:32665, `3`:32261, `6`:31812, `5`:31699, `8`:31118, `7`:30042, `9`:29117, `0`:22117, `*`:12287


## sequences

- Kind: synthetic
- Split counts: train=16000 (0.800), validation=2000 (0.100), test=2000 (0.100)
- OOD held-out samples: 2000
- Label verification all valid: True
- Empty samples: 0; duplicate inputs: 0; over context length: 0
- Train/validation/test input overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- Commutative/group overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0, 'train_ood': 0, 'test_ood': 0}
- No OOD leakage: True
- Task distribution (train): {'reverse': 3964, 'position': 3999, 'copy': 4043, 'alternating': 3994}

| split | samples | characters/bytes | file bytes | unknown-token rate | file SHA-256 (first 16) |
|---|---:|---:|---:|---:|---|
| train | 16000 | - | 1907865 | 0.000000 | `5217ca1e1bc014d4` |
| validation | 2000 | - | 238798 | 0.000000 | `46257ed89ed514fe` |
| test | 2000 | - | 238900 | 0.000000 | `92f871f71a00dfc9` |
| ood | 2000 | - | 271760 | 0.000000 | `30c722f959c16143` |

Top train characters: `e`:21518, `:`:19999, `o`:17611, `t`:17567, `r`:17533, `n`:17487, `i`:17396, `=`:16000, `p`:13661, `s`:13394, `a`:13391, `v`:9685


## logic

- Kind: synthetic
- Split counts: train=8000 (0.800), validation=1000 (0.100), test=1000 (0.100)
- OOD held-out samples: 1000
- Label verification all valid: True
- Empty samples: 0; duplicate inputs: 0; over context length: 0
- Train/validation/test input overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- Commutative/group overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0, 'train_ood': 0, 'test_ood': 0}
- No OOD leakage: True
- Task distribution (train): {'logic': 8000}

| split | samples | characters/bytes | file bytes | unknown-token rate | file SHA-256 (first 16) |
|---|---:|---:|---:|---:|---|
| train | 8000 | - | 911481 | 0.000000 | `04010f77c74fd52f` |
| validation | 1000 | - | 113964 | 0.000000 | `84d56f412679edd9` |
| test | 1000 | - | 113893 | 0.000000 | `346858a93fa03ab4` |
| ood | 1000 | - | 133323 | 0.000000 | `b97ee90830a90eef` |

Top train characters: ` `:52167, `N`:23088, `0`:20154, `(`:20025, `)`:20025, `1`:19988, `O`:18382, `R`:14499, `A`:9643, `D`:9643, `=`:8000, `X`:4754


## patterns

- Kind: synthetic
- Split counts: train=16000 (0.800), validation=2000 (0.100), test=2000 (0.100)
- OOD held-out samples: 1000
- Label verification all valid: True
- Empty samples: 0; duplicate inputs: 0; over context length: 0
- Train/validation/test input overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0}
- Commutative/group overlap: {'train_validation': 0, 'train_test': 0, 'validation_test': 0, 'train_ood': 0, 'test_ood': 0}
- No OOD leakage: True
- Task distribution (train): {'fibonacci_like': 3264, 'alternating_two_streams': 5983, 'arithmetic_progression': 4380, 'geometric_progression': 111, 'repeating_sequence': 2017, 'alphabetical_progression': 245}

| split | samples | characters/bytes | file bytes | unknown-token rate | file SHA-256 (first 16) |
|---|---:|---:|---:|---:|---|
| train | 16000 | - | 3515683 | 0.000000 | `cb1563cf1dd6c437` |
| validation | 2000 | - | 441008 | 0.000000 | `84cf28395700a6e8` |
| test | 2000 | - | 439826 | 0.000000 | `f6860bb9ed44d3da` |
| ood | 1000 | - | 224806 | 0.000000 | `a92dba674d96ff04` |

Top train characters: `,`:75678, `1`:35591, `2`:24578, `3`:22686, `4`:22385, `5`:21761, `6`:20775, `7`:19053, `8`:16222, `=`:16000, `0`:14567, `9`:14531
