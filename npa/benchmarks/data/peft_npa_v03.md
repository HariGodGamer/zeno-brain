
### gpt2: .npa now, against the saved baselines (ms, median and range of 5 runs)

| metric | npa before | npa now | raw (saved) | raw today (drift check) | peft (saved) | npa now vs raw / peft |
| --- | --- | --- | --- | --- | --- | --- |
| save one update | 12.9 (12.3-13.1) | 5.1 (4.6-5.3) | 6.6 (6.2-6.7) | 6.2 (5.5-6.3) | 30.4 (30.1-31.0) | npa wins (0.76x the time) / npa wins (0.17x the time) |
| cold load , v1 | 262.7 (253.8-297.3) | 171.6 (160.0-178.7) | 172.2 (167.7-177.1) | - | 365.7 (363.3-422.4) | tie (1.00x the time) / npa wins (0.47x the time) |
| cold load , v5 | 268.9 (265.9-271.5) | 178.4 (169.9-180.6) | 190.4 (179.7-193.2) | 193.8 (190.8-203.0) | 587.9 (566.2-605.4) | tie (0.94x the time) / npa wins (0.30x the time) |
| cold load  compacted, v5 | 238.8 (232.8-262.7) | 136.8 (131.0-151.5) | 162.6 (153.5-197.3) | - | - | npa wins (0.84x the time) / - |
| fold v5 into a new base | 586.3 (557.0-595.8) | 669.3 (643.7-734.9) | 309.3 (301.8-312.7) | - | - | npa LOSES (2.16x the time) / - |

### gpt2: damage and crashes (.npa only)

| test | result |
| --- | --- |
| last update damaged: cut short | 20x recovered |
| last update damaged: full length, tail zeroed | 20x recovered |
| one flipped bit: npa update 1 | reported: [1], loadable: [0], default load/save/rollback/compact: refused/refused/refused/refused, file unchanged, repair() dropped [1, 2, 3, 4, 5], full copy kept, now (0, True) |
| one flipped bit: npa update 2 | reported: [2], loadable: [0, 1], default load/save/rollback/compact: refused/refused/refused/refused, file unchanged, repair() dropped [2, 3, 4, 5], full copy kept, now (1, True) |
| one flipped bit: npa update 3 | reported: [3], loadable: [0, 1, 2], default load/save/rollback/compact: refused/refused/refused/refused, file unchanged, repair() dropped [3, 4, 5], full copy kept, now (2, True) |
| one flipped bit: npa update 4 | reported: [4], loadable: [0, 1, 2, 3], default load/save/rollback/compact: refused/refused/refused/refused, file unchanged, repair() dropped [4, 5], full copy kept, now (3, True) |
| one flipped bit: npa base, default load | SILENTLY WRONG |
| one flipped bit: npa base, verify=True | error on load (ValueError) |
| writer killed mid-save, 20x | 19x intact, 1x intact, torn tail ignored |
| rollback written to disk (ms) | 2.3 (1.9-4.3) |

### gpt2: v2 weights

| route | SHA-256 | same as the saved raw baseline |
| --- | --- | --- |
| npa, loaded directly | f842de93268c0625 | True |
| npa, rolled back from v5, new process | f842de93268c0625 | True |

### gpt2: runs rejected because the laptop was slow (importing packages took over 1.25x the usual time)

| stage | rejected |
| --- | --- |
| save | 0 |
| compact | 0 |
| cold | 0 |

### qwen: .npa now, against the saved baselines (ms, median and range of 5 runs)

| metric | npa before | npa now | raw (saved) | raw today (drift check) | peft (saved) | npa now vs raw / peft |
| --- | --- | --- | --- | --- | --- | --- |
| save one update | 116.8 (111.8-132.8) | 38.0 (30.2-40.9) | 43.5 (41.5-58.8) | 34.3 (28.9-38.8) | 221.3 (214.8-229.4) | npa wins (0.87x the time) / npa wins (0.17x the time) |
| cold load , v1 | 2,665 (2,616-2,796) | 1,255 (1,237-1,283) | 1,741 (1,616-1,778) | - | 3,220 (3,171-3,307) | npa wins (0.72x the time) / npa wins (0.39x the time) |
| cold load , v5 | 2,731 (2,642-2,774) | 1,309 (1,282-1,330) | 1,703 (1,684-1,736) | 1,707 (1,696-1,724) | 4,233 (4,214-4,295) | npa wins (0.77x the time) / npa wins (0.31x the time) |
| cold load  compacted, v5 | 2,565 (2,447-2,595) | 1,065 (1,052-1,090) | 1,619 (1,571-1,666) | - | - | npa wins (0.66x the time) / - |
| fold v5 into a new base | 8,647 (8,248-9,477) | 7,673 (7,486-7,949) | 4,338 (4,290-6,514) | - | - | npa LOSES (1.77x the time) / - |

### qwen: damage and crashes (.npa only)

| test | result |
| --- | --- |
| last update damaged: cut short | 20x recovered |
| last update damaged: full length, tail zeroed | 20x recovered |
| one flipped bit: npa update 1 | reported: [1], loadable: [0], default load/save/rollback/compact: refused/refused/refused/refused, file unchanged, repair() dropped [1, 2, 3, 4, 5], full copy kept, now (0, True) |
| one flipped bit: npa update 2 | reported: [2], loadable: [0, 1], default load/save/rollback/compact: refused/refused/refused/refused, file unchanged, repair() dropped [2, 3, 4, 5], full copy kept, now (1, True) |
| one flipped bit: npa update 3 | reported: [3], loadable: [0, 1, 2], default load/save/rollback/compact: refused/refused/refused/refused, file unchanged, repair() dropped [3, 4, 5], full copy kept, now (2, True) |
| one flipped bit: npa update 4 | reported: [4], loadable: [0, 1, 2, 3], default load/save/rollback/compact: refused/refused/refused/refused, file unchanged, repair() dropped [4, 5], full copy kept, now (3, True) |
| one flipped bit: npa base, default load | SILENTLY WRONG |
| one flipped bit: npa base, verify=True | error on load (ValueError) |
| writer killed mid-save, 20x | 15x intact, 5x intact, torn tail ignored |
| rollback written to disk (ms) | 0.8 (0.6-0.9) |

### qwen: v2 weights

| route | SHA-256 | same as the saved raw baseline |
| --- | --- | --- |
| npa, loaded directly | e2393038fe597dbb | True |
| npa, rolled back from v5, new process | e2393038fe597dbb | True |

### qwen: runs rejected because the laptop was slow (importing packages took over 1.25x the usual time)

| stage | rejected |
| --- | --- |
| save | 0 |
| compact | 0 |
| cold | 0 |
