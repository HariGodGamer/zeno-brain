
### setup

| params | GPU | torch | cold loads per cell |
| --- | --- | --- | --- |
| 124439808 | NVIDIA GeForce RTX 5050 Laptop GPU | 2.9.1+cu128 | 5 |

### dense: size and speed

| method | written, 20 updates (MB) | final size (MB) | ms per update | cold load CPU (ms) | cold load GPU (ms) | disk read / size (MB) | compaction (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| safetensors full rewrite | 4,977.9 | 248.9 | 341 | 313 (277-331) | 424 (402-463) | 251/249 | - |
| npa bitdelta_1bit | 311.1 | 560.1 | 367 | 3,368 (2,834-3,665) | 1,759 (1,180-1,879) | 560/560 | 2,893 -> 248.9 MB |
| npa sparse_topk 1% | 149.4 | 398.3 | 2,449 | 563 (541-581) | 641 (630-668) | 398/398 | 767 -> 248.9 MB |
| npa sparse_topk 5% | 746.7 | 995.6 | 4,909 | 1,578 (1,519-2,568) | 1,594 (1,509-2,372) | 996/996 | 1,581 -> 248.9 MB |
| npa after compaction | - | 248.9 | - | 231 (225-246) | 309 (289-334) | 249/249 | - |
| npa after compaction + SHA-256 | - | 248.9 | - | 397 (378-425) | 483 (447-505) | 249/249 | - |

### dense: quality vs exact FP16 weights

| method | mean cosine | rel. L2 | share of update lost | logit MSE | KL (nats/token) |
| --- | --- | --- | --- | --- | --- |
| safetensors full rewrite | 1.0000000 | 0.00e+00 | 0.0% | 0.00e+00 | 0.00e+00 |
| (no update at all) | 0.9990588 | 4.34e-02 | 100.0% | 1.39e+02 | 9.35e-01 |
| npa bitdelta_1bit | 0.9999789 | 6.55e-03 | 15.1% | 4.04e+00 | 4.70e-02 |
| npa sparse_topk 1% | 0.9995075 | 3.16e-02 | 72.8% | 8.28e+01 | 4.76e-01 |
| npa sparse_topk 5% | 0.9998919 | 1.48e-02 | 34.1% | 1.82e+01 | 8.91e-02 |

### lora: size and speed

| method | written, 20 updates (MB) | final size (MB) | ms per update | cold load CPU (ms) | cold load GPU (ms) | disk read / size (MB) | compaction (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| safetensors full rewrite | 4,977.9 | 248.9 | 311 | 304 (277-327) | 441 (417-469) | 251/249 | - |
| safetensors LoRA factors only | 47.4 | 296.3 | 9 | 1,481 (1,470-1,665) | 906 (903-949) | 296/296 | - |
| npa bitdelta_1bit | 212.4 | 461.3 | 222 | 1,337 (1,282-1,361) | 1,052 (969-1,085) | 461/461 | 1,594 -> 248.9 MB |
| npa sparse_topk 1% | 101.9 | 350.8 | 1,655 | 427 (423-443) | 663 (644-694) | 351/351 | 768 -> 248.9 MB |
| npa sparse_topk 5% | 509.6 | 758.5 | 2,949 | 1,179 (1,163-1,225) | 1,508 (1,469-1,518) | 759/759 | 899 -> 248.9 MB |
| npa after compaction | - | 248.9 | - | 218 (214-228) | 302 (279-322) | 249/249 | - |
| npa after compaction + SHA-256 | - | 248.9 | - | 367 (317-396) | 449 (431-466) | 249/249 | - |

### lora: quality vs exact FP16 weights

| method | mean cosine | rel. L2 | share of update lost | logit MSE | KL (nats/token) |
| --- | --- | --- | --- | --- | --- |
| safetensors full rewrite | 1.0000000 | 0.00e+00 | 0.0% | 0.00e+00 | 0.00e+00 |
| (no update at all) | 0.9998321 | 2.57e-02 | 100.0% | 7.80e+01 | 1.91e-02 |
| safetensors LoRA factors only | 1.0000000 | 3.24e-05 | 0.1% | 3.99e-05 | 1.77e-08 |
| npa bitdelta_1bit | 0.9999960 | 3.96e-03 | 15.4% | 7.67e-01 | 4.39e-04 |
| npa sparse_topk 1% | 0.9999201 | 1.78e-02 | 69.0% | 5.75e+01 | 9.73e-03 |
| npa sparse_topk 5% | 0.9999844 | 7.84e-03 | 30.5% | 1.66e+01 | 1.88e-03 |

### compact(prune_eps) on the original weights

| prune_eps | weights zeroed | file (MB) | KL (nats/token) |
| --- | --- | --- | --- |
| 0.001 | 0.8% | 248.9 | 1.97e-05 |
| 0.01 | 7.4% | 248.9 | 1.47e-02 |
| 0.03 | 20.7% | 248.9 | 2.84e-01 |
