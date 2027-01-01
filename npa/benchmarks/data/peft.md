Note: the qwen cold loads were measured twice. In the first attempt the laptop slowed down for about three of the
five rounds (importing the same packages took 3.5-4 s instead of 1.9 s), so this report uses the second attempt.
The first one is kept in peft.json under cold_first_attempt.

### gpt2: setup

| weights | original dtype | weights changed by FP16 | of those, turned to zero |
| --- | --- | --- | --- |
| 124,439,808 | torch.float32 | 124,423,782 (99.987%) | 43 |

### gpt2: disk (MB)

| method | per update | base + 5 updates |
| --- | --- | --- |
| npa | 2.36 | 260.71 |
| raw | 2.37 | 260.74 |
| peft | 2.37 | 260.76 |
| full safetensors file per version | 248.89 | 1,493.37 |

### gpt2: save one update (ms)

| method | median (min-max) of 5 runs | verdict | slowest of all 25 saves |
| --- | --- | --- | --- |
| npa | 12.9 (12.3-13.1) | - | 17.9 |
| raw | 6.2 (5.7-6.5) | npa LOSES (2.08x the time) | 6.9 |
| raw, flushed before rename | 6.6 (6.2-6.7) | npa LOSES (1.94x the time) | 7.8 |
| peft, default (no flush) | 27.0 (26.6-28.4) | npa wins (0.48x the time) | 35.6 |
| peft | 30.4 (30.1-31.0) | npa wins (0.42x the time) | 32.0 |

### gpt2: hot switch (ms) and GPU memory (GB)

| method | v1 -> v5 | verdict | v5 -> v1 | verdict | peak VRAM (torch) | GPU in use, all programs |
| --- | --- | --- | --- | --- | --- | --- |
| npa | 6.9 (6.9-7.9) | - | 5.0 (4.8-6.2) | - | 0.50 | 1.70 of 8.55 |
| raw | 4.6 (4.6-4.7) | npa LOSES (1.49x the time) | 4.4 (4.2-4.8) | npa LOSES (1.12x the time) | 0.51 | 1.71 of 8.55 |
| peft | 4.0 (3.8-4.1) | npa LOSES (1.73x the time) | 2.7 (2.6-3.0) | npa LOSES (1.83x the time) | 0.32 | 1.50 of 8.55 |
| peft merged | 18.4 (18.3-18.5) | npa wins (0.38x the time) | 27.8 (27.8-28.3) | npa wins (0.18x the time) | 0.32 | 1.52 of 8.55 |

### gpt2: one forward pass after the switch (ms)

| method | 256 tokens at v1 | 256 tokens at v5 | 1 tokens at v1 | 1 tokens at v5 |
| --- | --- | --- | --- | --- |
| npa | 6.9 (6.6-7.0) | 6.7 (6.5-7.0) | 5.4 (5.3-5.6) | 5.5 (5.3-5.6) |
| raw | 6.7 (6.6-7.0) | 6.9 (6.7-8.3) | 5.5 (5.4-6.0) | 6.0 (5.5-6.1) |
| peft | 11.3 (11.1-11.9) | 26.8 (25.6-28.4) | 10.1 (10.0-10.3) | 23.4 (22.7-25.6) |
| peft merged | 7.0 (6.8-7.1) | 7.0 (6.7-7.6) | 5.7 (5.6-6.0) | 5.7 (5.6-5.9) |

### gpt2: cold load to a runnable model on the GPU (ms)

| method | median (min-max), 5 runs | verdict vs npa, same version | least disk read / file size |
| --- | --- | --- | --- |
| npa, v1 | 263 (254-297) | - | 100% |
| raw, pread, v1 | 172 (168-177) | npa LOSES (1.53x the time) | 100% |
| peft, v1 | 366 (363-422) | npa wins (0.72x the time) | 100% |
| peft merged, v1 | 473 (460-491) | npa wins (0.56x the time) | 100% |
| npa, v5 | 269 (266-272) | - | 100% |
| raw, v5 | 366 (356-370) | npa wins (0.73x the time) | 101% |
| raw, pread, v5 | 190 (180-193) | npa LOSES (1.41x the time) | 100% |
| peft, v5 | 588 (566-605) | npa wins (0.46x the time) | 100% |
| peft merged, v5 | 697 (684-717) | npa wins (0.39x the time) | 100% |
| npa compacted, v5 | 239 (233-263) | - | 100% |
| full safetensors, v5 | 323 (315-352) | npa wins (0.74x the time) | 101% |
| full safetensors, pread, v5 | 163 (154-197) | npa LOSES (1.47x the time) | 100% |

### gpt2: fold v5 into a new base (ms)

| method | median (min-max), 5 runs | verdict |
| --- | --- | --- |
| npa | 586 (557-596) | - |
| raw | 309 (302-313) | npa LOSES (1.90x the time) |

### gpt2: damage and crashes

| test | method | result |
| --- | --- | --- |
| last update damaged: cut short | npa | 20x recovered |
| last update damaged: cut short | raw | 20x error on load (SafetensorError) |
| last update damaged: cut short | peft | 20x error on load (SafetensorError) |
| last update damaged: full length, tail zeroed | npa | 20x recovered |
| last update damaged: full length, tail zeroed | raw | 17x SILENTLY WRONG, 3x error on load (SafetensorError) |
| last update damaged: full length, tail zeroed | peft | 17x SILENTLY WRONG, 3x error on load (SafetensorError) |
| one flipped bit | npa update: current snapshot after v2 was hit | 1 |
| one flipped bit | npa update: v3 still on disk after the next save | False |
| one flipped bit | raw update | SILENTLY WRONG |
| one flipped bit | peft update | SILENTLY WRONG |
| one flipped bit | npa base, default load | SILENTLY WRONG |
| one flipped bit | npa base, verify=True | error on load (ValueError) |
| one flipped bit | raw and peft base | SILENTLY WRONG |
| writer killed mid-save, 20x | npa | 17x intact, 3x intact, torn tail ignored |
| writer killed mid-save, 20x | raw | 2x error on load (RuntimeError), 1 s later: intact, 18x intact, 5x orphaned temp file left behind (9 MB in total) |
| writer killed mid-save, 20x | raw, flushed before rename | 2x error on load (RuntimeError), 1 s later: intact, 18x intact, 5x orphaned temp file left behind (12 MB in total) |
| writer killed mid-save, 20x | peft | 20x intact, 1x orphaned temp file left behind (2 MB in total) |

### gpt2: back to v2

| route | SHA-256 of the changed matrices | same as npa loaded directly |
| --- | --- | --- |
| npa, loaded directly | f842de93268c0625 | True |
| raw, loaded directly | f842de93268c0625 | True |
| npa, rolled back from v5, new process | f842de93268c0625 | True |
| npa, switched back after 6 round trips | f842de93268c0625 | True |
| raw, switched back after 6 round trips | f842de93268c0625 | True |

### gpt2: accuracy

| method | weights changed by 6 round trips, then v2 | largest logit change | v5: KL vs npa | v5: largest log-prob gap |
| --- | --- | --- | --- | --- |
| npa | 0.00% | 0 | 0.0e+00 | 0 |
| raw | 0.00% | 0 | 0.0e+00 | 0 |
| peft | 0.00% | 0 | 3.1e-04 | 0.081 |
| peft merged | 2.21% | 0.125 | 3.2e-04 | 0.081 |

### gpt2: npa rollback written to disk (ms)

| median (min-max), 5 runs |
| --- |
| 0.8 (0.6-2.5) |

### qwen: setup

| weights | original dtype | weights changed by FP16 | of those, turned to zero |
| --- | --- | --- | --- |
| 1,543,714,304 | torch.bfloat16 | 62,672 (0.004%) | 479 |

### qwen: disk (MB)

| method | per update | base + 5 updates |
| --- | --- | --- |
| npa | 18.47 | 3,179.83 |
| raw | 18.51 | 3,180.00 |
| peft | 18.52 | 3,180.05 |
| full safetensors file per version | 3,087.47 | 18,524.80 |

### qwen: save one update (ms)

| method | median (min-max) of 5 runs | verdict | slowest of all 25 saves |
| --- | --- | --- | --- |
| npa | 116.8 (111.8-132.8) | - | 156.1 |
| raw | 48.3 (44.7-65.3) | npa LOSES (2.42x the time) | 73.4 |
| raw, flushed before rename | 43.5 (41.5-58.8) | npa LOSES (2.68x the time) | 102.0 |
| peft, default (no flush) | 209.3 (196.6-214.8) | npa wins (0.56x the time) | 240.6 |
| peft | 221.3 (214.8-229.4) | npa wins (0.53x the time) | 301.9 |

### qwen: hot switch (ms) and GPU memory (GB)

| method | v1 -> v5 | verdict | v5 -> v1 | verdict | peak VRAM (torch) | GPU in use, all programs |
| --- | --- | --- | --- | --- | --- | --- |
| npa | 88.7 (87.7-92.4) | - | 81.7 (79.7-83.4) | - | 5.95 | 7.55 of 8.55 |
| raw | 80.0 (79.0-83.4) | npa LOSES (1.11x the time) | 78.8 (78.3-82.6) | tie (1.04x the time) | 5.97 | 7.59 of 8.55 |
| peft | 17.5 (17.1-18.8) | npa LOSES (5.06x the time) | 12.1 (11.4-12.7) | npa LOSES (6.76x the time) | 3.35 | 4.56 of 8.55 |
| peft merged | 146.4 (144.7-150.6) | npa wins (0.61x the time) | 218.1 (217.2-224.0) | npa wins (0.37x the time) | 3.35 | 4.59 of 8.55 |

### qwen: one forward pass after the switch (ms)

| method | 256 tokens at v1 | 256 tokens at v5 | 1 tokens at v1 | 1 tokens at v5 |
| --- | --- | --- | --- | --- |
| npa | 45.2 (43.1-46.5) | 45.3 (43.8-46.3) | 28.3 (27.5-34.4) | 28.4 (28.2-30.7) |
| raw | 45.0 (43.9-45.4) | 44.7 (42.4-48.2) | 31.5 (30.6-32.6) | 30.7 (29.3-33.7) |
| peft | 63.0 (57.3-65.4) | 124.6 (114.5-144.2) | 46.6 (44.3-49.7) | 102.4 (98.0-117.0) |
| peft merged | 43.1 (42.1-45.6) | 45.5 (44.1-47.0) | 30.2 (28.1-32.4) | 31.9 (29.3-33.0) |

### qwen: cold load to a runnable model on the GPU (ms)

| method | median (min-max), 5 runs | verdict vs npa, same version | least disk read / file size |
| --- | --- | --- | --- |
| npa, v1 | 2,665 (2,616-2,796) | - | 100% |
| raw, pread, v1 | 1,741 (1,616-1,778) | npa LOSES (1.53x the time) | 100% |
| peft, v1 | 3,220 (3,171-3,307) | npa wins (0.83x the time) | 100% |
| peft merged, v1 | 3,377 (3,305-3,403) | npa wins (0.79x the time) | 100% |
| npa, v5 | 2,731 (2,642-2,774) | - | 100% |
| raw, v5 | 3,360 (3,193-3,728) | npa wins (0.81x the time) | 100% |
| raw, pread, v5 | 1,703 (1,684-1,736) | npa LOSES (1.60x the time) | 100% |
| peft, v5 | 4,233 (4,214-4,295) | npa wins (0.65x the time) | 100% |
| peft merged, v5 | 4,615 (4,412-4,685) | npa wins (0.59x the time) | 100% |
| npa compacted, v5 | 2,565 (2,447-2,595) | - | 100% |
| full safetensors, v5 | 3,188 (3,141-3,238) | npa wins (0.80x the time) | 100% |
| full safetensors, pread, v5 | 1,619 (1,571-1,666) | npa LOSES (1.58x the time) | 100% |

### qwen: fold v5 into a new base (ms)

| method | median (min-max), 5 runs | verdict |
| --- | --- | --- |
| npa | 8,647 (8,248-9,477) | - |
| raw | 4,338 (4,290-6,514) | npa LOSES (1.99x the time) |

### qwen: damage and crashes

| test | method | result |
| --- | --- | --- |
| last update damaged: cut short | npa | 20x recovered |
| last update damaged: cut short | raw | 20x error on load (SafetensorError) |
| last update damaged: cut short | peft | 20x error on load (SafetensorError) |
| last update damaged: full length, tail zeroed | npa | 20x recovered |
| last update damaged: full length, tail zeroed | raw | 17x SILENTLY WRONG, 3x error on load (SafetensorError) |
| last update damaged: full length, tail zeroed | peft | 17x SILENTLY WRONG, 3x error on load (SafetensorError) |
| one flipped bit | npa update: current snapshot after v2 was hit | 1 |
| one flipped bit | npa update: v3 still on disk after the next save | False |
| one flipped bit | raw update | SILENTLY WRONG |
| one flipped bit | peft update | SILENTLY WRONG |
| one flipped bit | npa base, default load | SILENTLY WRONG |
| one flipped bit | npa base, verify=True | error on load (ValueError) |
| one flipped bit | raw and peft base | SILENTLY WRONG |
| writer killed mid-save, 20x | npa | 15x intact, 5x intact, torn tail ignored |
| writer killed mid-save, 20x | raw | 3x error on load (RuntimeError), 1 s later: intact, 17x intact, 8x orphaned temp file left behind (130 MB in total) |
| writer killed mid-save, 20x | raw, flushed before rename | 2x error on load (RuntimeError), 1 s later: intact, 18x intact, 6x orphaned temp file left behind (111 MB in total) |
| writer killed mid-save, 20x | peft | 20x intact |

### qwen: back to v2

| route | SHA-256 of the changed matrices | same as npa loaded directly |
| --- | --- | --- |
| npa, loaded directly | e2393038fe597dbb | True |
| raw, loaded directly | e2393038fe597dbb | True |
| npa, rolled back from v5, new process | e2393038fe597dbb | True |
| npa, switched back after 6 round trips | e2393038fe597dbb | True |
| raw, switched back after 6 round trips | e2393038fe597dbb | True |

### qwen: accuracy

| method | weights changed by 6 round trips, then v2 | largest logit change | v5: KL vs npa | v5: largest log-prob gap |
| --- | --- | --- | --- | --- |
| npa | 0.00% | 0 | 0.0e+00 | 0 |
| raw | 0.00% | 0 | 0.0e+00 | 0 |
| peft | 0.00% | 0 | 3.0e-05 | 0.4 |
| peft merged | 2.57% | 0.0391 | 1.6e-05 | 0.29 |

### qwen: npa rollback written to disk (ms)

| median (min-max), 5 runs |
| --- |
| 0.9 (0.8-2.3) |
