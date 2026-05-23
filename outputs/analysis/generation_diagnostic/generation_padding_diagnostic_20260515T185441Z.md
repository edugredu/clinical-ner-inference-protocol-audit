# Generation Padding Diagnostic

- generated_utc: `2026-05-15T19:01:28.393704+00:00`
- summary_csv: `outputs/analysis/diagnostic/generation_padding_diagnostic_20260515T185441Z.csv`
- details_jsonl: `outputs/analysis/diagnostic/generation_padding_diagnostic_20260515T185441Z.jsonl`
- torch: `2.7.1+cu126`
- transformers: `4.56.1`
- cuda: `{'available': True, 'version': '12.6', 'device_count': 1, 'device_name': 'NVIDIA A100-SXM4-40GB'}`

| Case | Chunk | Condition | Prompt tokens | Padded len | First token | Parsed entities |
|---|---|---|---:|---:|---|---:|
| prereg_rank | `public_doc_0069::c0` | batchone_no_padding | 622 | 622 | `###` | 4 |
| prereg_rank | `public_doc_0069::c0` | rightpad64 | 622 | 840 | ` ###` | 4 |
| prereg_rank | `public_doc_0069::c0` | leftpad64 | 622 | 840 | `###` | 4 |
| prereg_rank | `public_doc_0070::c0` | batchone_no_padding | 659 | 659 | `###` | 12 |
| prereg_rank | `public_doc_0070::c0` | rightpad64 | 659 | 715 | `###` | 12 |
| prereg_rank | `public_doc_0070::c0` | leftpad64 | 659 | 715 | `###` | 12 |
| prereg_rank | `public_doc_0070::c1` | batchone_no_padding | 315 | 315 | `###` | 12 |
| prereg_rank | `public_doc_0070::c1` | rightpad64 | 315 | 715 | ` ###` | 12 |
| prereg_rank | `public_doc_0070::c1` | leftpad64 | 315 | 715 | `###` | 12 |
| prereg_rank | `public_doc_0071::c0` | batchone_no_padding | 467 | 467 | `###` | 4 |
| prereg_rank | `public_doc_0071::c0` | rightpad64 | 467 | 840 | ` ###` | 4 |
| prereg_rank | `public_doc_0071::c0` | leftpad64 | 467 | 840 | `###` | 4 |
| prereg_rank | `public_doc_0072::c0` | batchone_no_padding | 731 | 731 | `###` | 16 |
| prereg_rank | `public_doc_0072::c0` | rightpad64 | 731 | 731 | `###` | 16 |
| prereg_rank | `public_doc_0072::c0` | leftpad64 | 731 | 731 | `###` | 16 |
| prereg_rank | `public_doc_0072::c1` | batchone_no_padding | 450 | 450 | `###` | 16 |
| prereg_rank | `public_doc_0072::c1` | rightpad64 | 450 | 731 | ` ###` | 16 |
| prereg_rank | `public_doc_0072::c1` | leftpad64 | 450 | 731 | `###` | 16 |
| prereg_rank | `public_doc_0073::c0` | batchone_no_padding | 636 | 636 | `###` | 18 |
| prereg_rank | `public_doc_0073::c0` | rightpad64 | 636 | 731 | ` ###` | 10 |
| prereg_rank | `public_doc_0073::c0` | leftpad64 | 636 | 731 | `###` | 18 |
| prereg_rank | `public_doc_0073::c1` | batchone_no_padding | 441 | 441 | `###` | 18 |
| prereg_rank | `public_doc_0073::c1` | rightpad64 | 441 | 731 | ` ###` | 10 |
| prereg_rank | `public_doc_0073::c1` | leftpad64 | 441 | 731 | `###` | 18 |
| prereg_rank | `public_doc_0074::c0` | batchone_no_padding | 486 | 486 | `###` | 4 |
| prereg_rank | `public_doc_0074::c0` | rightpad64 | 486 | 731 | ` ###` | 0 |
| prereg_rank | `public_doc_0074::c0` | leftpad64 | 486 | 731 | `###` | 4 |
| prereg_rank | `public_doc_0075::c0` | batchone_no_padding | 566 | 566 | `###` | 7 |
| prereg_rank | `public_doc_0075::c0` | rightpad64 | 566 | 715 | ` ###` | 0 |
| prereg_rank | `public_doc_0075::c0` | leftpad64 | 566 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0076::c0` | batchone_no_padding | 668 | 668 | `###` | 5 |
| prereg_rank | `public_doc_0076::c0` | rightpad64 | 668 | 715 | `###` | 0 |
| prereg_rank | `public_doc_0076::c0` | leftpad64 | 668 | 715 | `###` | 5 |
| prereg_rank | `public_doc_0066::c0` | batchone_no_padding | 470 | 470 | `###` | 5 |
| prereg_rank | `public_doc_0066::c0` | rightpad64 | 470 | 840 | ` ###` | 0 |
| prereg_rank | `public_doc_0066::c0` | leftpad64 | 470 | 840 | `###` | 5 |
| prereg_rank | `public_doc_0077::c0` | batchone_no_padding | 655 | 655 | `###` | 12 |
| prereg_rank | `public_doc_0077::c0` | rightpad64 | 655 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0077::c0` | leftpad64 | 655 | 840 | `###` | 12 |
| prereg_rank | `public_doc_0077::c1` | batchone_no_padding | 273 | 273 | `###` | 12 |
| prereg_rank | `public_doc_0077::c1` | rightpad64 | 273 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0077::c1` | leftpad64 | 273 | 840 | `###` | 12 |
| prereg_rank | `public_doc_0078::c0` | batchone_no_padding | 662 | 662 | `###` | 10 |
| prereg_rank | `public_doc_0078::c0` | rightpad64 | 662 | 715 | `###` | 3 |
| prereg_rank | `public_doc_0078::c0` | leftpad64 | 662 | 715 | `###` | 10 |
| prereg_rank | `public_doc_0078::c1` | batchone_no_padding | 630 | 630 | `###` | 10 |
| prereg_rank | `public_doc_0078::c1` | rightpad64 | 630 | 715 | ` ###` | 3 |
| prereg_rank | `public_doc_0078::c1` | leftpad64 | 630 | 715 | `###` | 10 |
| prereg_rank | `public_doc_0078::c2` | batchone_no_padding | 263 | 263 | `###` | 10 |
| prereg_rank | `public_doc_0078::c2` | rightpad64 | 263 | 715 | ` ###` | 3 |
| prereg_rank | `public_doc_0078::c2` | leftpad64 | 263 | 715 | `###` | 10 |
| prereg_rank | `public_doc_0079::c0` | batchone_no_padding | 678 | 678 | `###` | 23 |
| prereg_rank | `public_doc_0079::c0` | rightpad64 | 678 | 840 | ` ###` | 23 |
| prereg_rank | `public_doc_0079::c0` | leftpad64 | 678 | 840 | `###` | 23 |
| prereg_rank | `public_doc_0079::c1` | batchone_no_padding | 450 | 450 | `###` | 23 |
| prereg_rank | `public_doc_0079::c1` | rightpad64 | 450 | 840 | ` ###` | 23 |
| prereg_rank | `public_doc_0079::c1` | leftpad64 | 450 | 840 | `###` | 23 |
| prereg_rank | `public_doc_0080::c0` | batchone_no_padding | 653 | 653 | `###` | 14 |
| prereg_rank | `public_doc_0080::c0` | rightpad64 | 653 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0080::c0` | leftpad64 | 653 | 840 | `###` | 14 |
| prereg_rank | `public_doc_0080::c1` | batchone_no_padding | 471 | 471 | `###` | 14 |
| prereg_rank | `public_doc_0080::c1` | rightpad64 | 471 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0080::c1` | leftpad64 | 471 | 840 | `###` | 14 |
| prereg_rank | `public_doc_0081::c0` | batchone_no_padding | 667 | 667 | `###` | 5 |
| prereg_rank | `public_doc_0081::c0` | rightpad64 | 667 | 840 | ` ###` | 0 |
| prereg_rank | `public_doc_0081::c0` | leftpad64 | 667 | 840 | `###` | 5 |
| prereg_rank | `public_doc_0081::c1` | batchone_no_padding | 418 | 418 | `###` | 5 |
| prereg_rank | `public_doc_0081::c1` | rightpad64 | 418 | 840 | ` ###` | 0 |
| prereg_rank | `public_doc_0081::c1` | leftpad64 | 418 | 840 | `###` | 5 |
| prereg_rank | `public_doc_0082::c0` | batchone_no_padding | 667 | 667 | `###` | 18 |
| prereg_rank | `public_doc_0082::c0` | rightpad64 | 667 | 840 | ` ###` | 15 |
| prereg_rank | `public_doc_0082::c0` | leftpad64 | 667 | 840 | `###` | 18 |
| prereg_rank | `public_doc_0082::c1` | batchone_no_padding | 241 | 241 | `###` | 18 |
| prereg_rank | `public_doc_0082::c1` | rightpad64 | 241 | 840 | ` ###` | 15 |
| prereg_rank | `public_doc_0082::c1` | leftpad64 | 241 | 840 | `###` | 18 |
| prereg_rank | `public_doc_0083::c0` | batchone_no_padding | 636 | 636 | `###` | 11 |
| prereg_rank | `public_doc_0083::c0` | rightpad64 | 636 | 731 | ` ###` | 10 |
| prereg_rank | `public_doc_0083::c0` | leftpad64 | 636 | 731 | `###` | 11 |
| prereg_rank | `public_doc_0083::c1` | batchone_no_padding | 460 | 460 | `###` | 11 |
| prereg_rank | `public_doc_0083::c1` | rightpad64 | 460 | 731 | ` ###` | 10 |
| prereg_rank | `public_doc_0083::c1` | leftpad64 | 460 | 731 | `###` | 11 |
| prereg_rank | `public_doc_0084::c0` | batchone_no_padding | 673 | 673 | `###` | 14 |
| prereg_rank | `public_doc_0084::c0` | rightpad64 | 673 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0084::c0` | leftpad64 | 673 | 840 | `###` | 14 |
| prereg_rank | `public_doc_0084::c1` | batchone_no_padding | 490 | 490 | `###` | 14 |
| prereg_rank | `public_doc_0084::c1` | rightpad64 | 490 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0084::c1` | leftpad64 | 490 | 840 | `###` | 14 |
| prereg_rank | `public_doc_0085::c0` | batchone_no_padding | 653 | 653 | `###` | 8 |
| prereg_rank | `public_doc_0085::c0` | rightpad64 | 653 | 840 | ` ###` | 8 |
| prereg_rank | `public_doc_0085::c0` | leftpad64 | 653 | 840 | `###` | 8 |
| prereg_rank | `public_doc_0085::c1` | batchone_no_padding | 342 | 342 | `###` | 8 |
| prereg_rank | `public_doc_0085::c1` | rightpad64 | 342 | 840 | ` ###` | 8 |
| prereg_rank | `public_doc_0085::c1` | leftpad64 | 342 | 840 | `###` | 8 |
| prereg_rank | `public_doc_0086::c0` | batchone_no_padding | 676 | 676 | `###` | 13 |
| prereg_rank | `public_doc_0086::c0` | rightpad64 | 676 | 840 | ` ###` | 7 |
| prereg_rank | `public_doc_0086::c0` | leftpad64 | 676 | 840 | `###` | 11 |
| prereg_rank | `public_doc_0086::c1` | batchone_no_padding | 701 | 701 | `###` | 13 |
| prereg_rank | `public_doc_0086::c1` | rightpad64 | 701 | 840 | ` ###` | 7 |
| prereg_rank | `public_doc_0086::c1` | leftpad64 | 701 | 840 | `###` | 11 |
| prereg_rank | `public_doc_0086::c2` | batchone_no_padding | 345 | 345 | `###` | 13 |
| prereg_rank | `public_doc_0086::c2` | rightpad64 | 345 | 840 | ` ###` | 7 |
| prereg_rank | `public_doc_0086::c2` | leftpad64 | 345 | 840 | `###` | 11 |
| prereg_rank | `public_doc_0087::c0` | batchone_no_padding | 542 | 542 | `###` | 8 |
| prereg_rank | `public_doc_0087::c0` | rightpad64 | 542 | 731 | ` ###` | 8 |
| prereg_rank | `public_doc_0087::c0` | leftpad64 | 542 | 731 | `###` | 8 |
| prereg_rank | `public_doc_0088::c0` | batchone_no_padding | 645 | 645 | `###` | 13 |
| prereg_rank | `public_doc_0088::c0` | rightpad64 | 645 | 731 | ` ###` | 12 |
| prereg_rank | `public_doc_0088::c0` | leftpad64 | 645 | 731 | `###` | 13 |
| prereg_rank | `public_doc_0088::c1` | batchone_no_padding | 218 | 218 | `###` | 13 |
| prereg_rank | `public_doc_0088::c1` | rightpad64 | 218 | 731 | ` ###` | 12 |
| prereg_rank | `public_doc_0088::c1` | leftpad64 | 218 | 731 | `###` | 13 |
| prereg_rank | `public_doc_0089::c0` | batchone_no_padding | 645 | 645 | `###` | 10 |
| prereg_rank | `public_doc_0089::c0` | rightpad64 | 645 | 840 | ` ###` | 10 |
| prereg_rank | `public_doc_0089::c0` | leftpad64 | 645 | 840 | `###` | 10 |
| prereg_rank | `public_doc_0089::c1` | batchone_no_padding | 611 | 611 | `###` | 10 |
| prereg_rank | `public_doc_0089::c1` | rightpad64 | 611 | 840 | ` ###` | 10 |
| prereg_rank | `public_doc_0089::c1` | leftpad64 | 611 | 840 | `###` | 10 |
| prereg_rank | `public_doc_0090::c0` | batchone_no_padding | 647 | 647 | `###` | 7 |
| prereg_rank | `public_doc_0090::c0` | rightpad64 | 647 | 715 | ` ###` | 7 |
| prereg_rank | `public_doc_0090::c0` | leftpad64 | 647 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0090::c1` | batchone_no_padding | 328 | 328 | `###` | 7 |
| prereg_rank | `public_doc_0090::c1` | rightpad64 | 328 | 715 | ` ###` | 7 |
| prereg_rank | `public_doc_0090::c1` | leftpad64 | 328 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0091::c0` | batchone_no_padding | 647 | 647 | `###` | 8 |
| prereg_rank | `public_doc_0091::c0` | rightpad64 | 647 | 715 | `###` | 8 |
| prereg_rank | `public_doc_0091::c0` | leftpad64 | 647 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0091::c1` | batchone_no_padding | 207 | 207 | `###` | 8 |
| prereg_rank | `public_doc_0091::c1` | rightpad64 | 207 | 715 | ` ###` | 8 |
| prereg_rank | `public_doc_0091::c1` | leftpad64 | 207 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0092::c0` | batchone_no_padding | 638 | 638 | `###` | 6 |
| prereg_rank | `public_doc_0092::c0` | rightpad64 | 638 | 840 | ` ###` | 6 |
| prereg_rank | `public_doc_0092::c0` | leftpad64 | 638 | 840 | `###` | 6 |
| prereg_rank | `public_doc_0093::c0` | batchone_no_padding | 617 | 617 | `###` | 6 |
| prereg_rank | `public_doc_0093::c0` | rightpad64 | 617 | 715 | `###` | 5 |
| prereg_rank | `public_doc_0093::c0` | leftpad64 | 617 | 715 | `###` | 6 |
| prereg_rank | `public_doc_0093::c1` | batchone_no_padding | 323 | 323 | `###` | 6 |
| prereg_rank | `public_doc_0093::c1` | rightpad64 | 323 | 715 | ` ###` | 5 |
| prereg_rank | `public_doc_0093::c1` | leftpad64 | 323 | 715 | `###` | 6 |
| prereg_rank | `public_doc_0094::c0` | batchone_no_padding | 711 | 711 | `###` | 23 |
| prereg_rank | `public_doc_0094::c0` | rightpad64 | 711 | 840 | ` ###` | 23 |
| prereg_rank | `public_doc_0094::c0` | leftpad64 | 711 | 840 | `###` | 22 |
| prereg_rank | `public_doc_0094::c1` | batchone_no_padding | 674 | 674 | `###` | 23 |
| prereg_rank | `public_doc_0094::c1` | rightpad64 | 674 | 715 | ` ###` | 23 |
| prereg_rank | `public_doc_0094::c1` | leftpad64 | 674 | 715 | `###` | 22 |
| prereg_rank | `public_doc_0095::c0` | batchone_no_padding | 724 | 724 | `###` | 4 |
| prereg_rank | `public_doc_0095::c0` | rightpad64 | 724 | 840 | ` ###` | 1 |
| prereg_rank | `public_doc_0095::c0` | leftpad64 | 724 | 840 | `###` | 4 |
| prereg_rank | `public_doc_0095::c1` | batchone_no_padding | 440 | 440 | `###` | 4 |
| prereg_rank | `public_doc_0095::c1` | rightpad64 | 440 | 840 | ` ###` | 1 |
| prereg_rank | `public_doc_0095::c1` | leftpad64 | 440 | 840 | `###` | 4 |
| prereg_rank | `public_doc_0096::c0` | batchone_no_padding | 456 | 456 | `###` | 2 |
| prereg_rank | `public_doc_0096::c0` | rightpad64 | 456 | 840 | ` ###` | 2 |
| prereg_rank | `public_doc_0096::c0` | leftpad64 | 456 | 840 | `###` | 2 |
| prereg_rank | `public_doc_0097::c0` | batchone_no_padding | 715 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0097::c0` | rightpad64 | 715 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0097::c0` | leftpad64 | 715 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0097::c1` | batchone_no_padding | 538 | 538 | `###` | 7 |
| prereg_rank | `public_doc_0097::c1` | rightpad64 | 538 | 715 | ` ###` | 7 |
| prereg_rank | `public_doc_0097::c1` | leftpad64 | 538 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0098::c0` | batchone_no_padding | 606 | 606 | `###` | 14 |
| prereg_rank | `public_doc_0098::c0` | rightpad64 | 606 | 715 | ` ###` | 14 |
| prereg_rank | `public_doc_0098::c0` | leftpad64 | 606 | 715 | `###` | 14 |
| prereg_rank | `public_doc_0098::c1` | batchone_no_padding | 611 | 611 | `###` | 14 |
| prereg_rank | `public_doc_0098::c1` | rightpad64 | 611 | 715 | ` ###` | 14 |
| prereg_rank | `public_doc_0098::c1` | leftpad64 | 611 | 715 | `###` | 14 |
| prereg_rank | `public_doc_0098::c2` | batchone_no_padding | 569 | 569 | `###` | 14 |
| prereg_rank | `public_doc_0098::c2` | rightpad64 | 569 | 715 | ` ###` | 14 |
| prereg_rank | `public_doc_0098::c2` | leftpad64 | 569 | 715 | `###` | 14 |
| prereg_rank | `public_doc_0098::c3` | batchone_no_padding | 210 | 210 | `###` | 14 |
| prereg_rank | `public_doc_0098::c3` | rightpad64 | 210 | 715 | ` ###` | 14 |
| prereg_rank | `public_doc_0098::c3` | leftpad64 | 210 | 715 | `###` | 14 |
| prereg_rank | `public_doc_0099::c0` | batchone_no_padding | 696 | 696 | `###` | 11 |
| prereg_rank | `public_doc_0099::c0` | rightpad64 | 696 | 715 | ` ###` | 12 |
| prereg_rank | `public_doc_0099::c0` | leftpad64 | 696 | 715 | `###` | 11 |
| prereg_rank | `public_doc_0099::c1` | batchone_no_padding | 299 | 299 | `###` | 11 |
| prereg_rank | `public_doc_0099::c1` | rightpad64 | 299 | 715 | ` ###` | 12 |
| prereg_rank | `public_doc_0099::c1` | leftpad64 | 299 | 715 | `###` | 11 |
| prereg_rank | `public_doc_0100::c0` | batchone_no_padding | 556 | 556 | `###` | 6 |
| prereg_rank | `public_doc_0100::c0` | rightpad64 | 556 | 840 | ` ###` | 6 |
| prereg_rank | `public_doc_0100::c0` | leftpad64 | 556 | 840 | `###` | 6 |
| prereg_rank | `public_doc_0101::c0` | batchone_no_padding | 613 | 613 | `###` | 13 |
| prereg_rank | `public_doc_0101::c0` | rightpad64 | 613 | 731 | ` ###` | 1 |
| prereg_rank | `public_doc_0101::c0` | leftpad64 | 613 | 731 | `###` | 13 |
| prereg_rank | `public_doc_0101::c1` | batchone_no_padding | 246 | 246 | `###` | 13 |
| prereg_rank | `public_doc_0101::c1` | rightpad64 | 246 | 731 | ` ###` | 1 |
| prereg_rank | `public_doc_0101::c1` | leftpad64 | 246 | 731 | `###` | 13 |
| prereg_rank | `public_doc_0102::c0` | batchone_no_padding | 663 | 663 | `###` | 16 |
| prereg_rank | `public_doc_0102::c0` | rightpad64 | 663 | 715 | `###` | 16 |
| prereg_rank | `public_doc_0102::c0` | leftpad64 | 663 | 715 | `###` | 16 |
| prereg_rank | `public_doc_0102::c1` | batchone_no_padding | 418 | 418 | `###` | 16 |
| prereg_rank | `public_doc_0102::c1` | rightpad64 | 418 | 715 | ` ###` | 16 |
| prereg_rank | `public_doc_0102::c1` | leftpad64 | 418 | 715 | `###` | 16 |
| prereg_rank | `public_doc_0103::c0` | batchone_no_padding | 660 | 660 | `###` | 8 |
| prereg_rank | `public_doc_0103::c0` | rightpad64 | 660 | 840 | ` ###` | 8 |
| prereg_rank | `public_doc_0103::c0` | leftpad64 | 660 | 840 | `###` | 8 |
| prereg_rank | `public_doc_0103::c1` | batchone_no_padding | 840 | 840 | `###` | 8 |
| prereg_rank | `public_doc_0103::c1` | rightpad64 | 840 | 840 | `###` | 8 |
| prereg_rank | `public_doc_0103::c1` | leftpad64 | 840 | 840 | `###` | 8 |
| prereg_rank | `public_doc_0103::c2` | batchone_no_padding | 365 | 365 | `###` | 8 |
| prereg_rank | `public_doc_0103::c2` | rightpad64 | 365 | 840 | ` ###` | 8 |
| prereg_rank | `public_doc_0103::c2` | leftpad64 | 365 | 840 | `###` | 8 |
| prereg_rank | `public_doc_0104::c0` | batchone_no_padding | 691 | 691 | `###` | 16 |
| prereg_rank | `public_doc_0104::c0` | rightpad64 | 691 | 840 | ` ###` | 16 |
| prereg_rank | `public_doc_0104::c0` | leftpad64 | 691 | 840 | `###` | 16 |
| prereg_rank | `public_doc_0104::c1` | batchone_no_padding | 449 | 449 | `###` | 16 |
| prereg_rank | `public_doc_0104::c1` | rightpad64 | 449 | 840 | ` ###` | 16 |
| prereg_rank | `public_doc_0104::c1` | leftpad64 | 449 | 840 | `###` | 16 |
| prereg_rank | `public_doc_0105::c0` | batchone_no_padding | 631 | 631 | `###` | 10 |
| prereg_rank | `public_doc_0105::c0` | rightpad64 | 631 | 840 | ` ###` | 8 |
| prereg_rank | `public_doc_0105::c0` | leftpad64 | 631 | 840 | `###` | 10 |
| prereg_rank | `public_doc_0105::c1` | batchone_no_padding | 337 | 337 | `###` | 10 |
| prereg_rank | `public_doc_0105::c1` | rightpad64 | 337 | 840 | ` ###` | 8 |
| prereg_rank | `public_doc_0105::c1` | leftpad64 | 337 | 840 | `###` | 10 |
| prereg_rank | `public_doc_0106::c0` | batchone_no_padding | 655 | 655 | `###` | 21 |
| prereg_rank | `public_doc_0106::c0` | rightpad64 | 655 | 715 | `###` | 21 |
| prereg_rank | `public_doc_0106::c0` | leftpad64 | 655 | 715 | `###` | 21 |
| prereg_rank | `public_doc_0106::c1` | batchone_no_padding | 551 | 551 | `###` | 21 |
| prereg_rank | `public_doc_0106::c1` | rightpad64 | 551 | 715 | ` ###` | 21 |
| prereg_rank | `public_doc_0106::c1` | leftpad64 | 551 | 715 | `###` | 21 |
| prereg_rank | `public_doc_0107::c0` | batchone_no_padding | 688 | 688 | `###` | 30 |
| prereg_rank | `public_doc_0107::c0` | rightpad64 | 688 | 840 | ` ###` | 19 |
| prereg_rank | `public_doc_0107::c0` | leftpad64 | 688 | 840 | `###` | 30 |
| prereg_rank | `public_doc_0107::c1` | batchone_no_padding | 726 | 726 | `###` | 30 |
| prereg_rank | `public_doc_0107::c1` | rightpad64 | 726 | 840 | ` ###` | 19 |
| prereg_rank | `public_doc_0107::c1` | leftpad64 | 726 | 840 | `###` | 30 |
| prereg_rank | `public_doc_0107::c2` | batchone_no_padding | 416 | 416 | `###` | 30 |
| prereg_rank | `public_doc_0107::c2` | rightpad64 | 416 | 840 | ` ###` | 19 |
| prereg_rank | `public_doc_0107::c2` | leftpad64 | 416 | 840 | `###` | 30 |
| prereg_rank | `public_doc_0108::c0` | batchone_no_padding | 682 | 682 | `###` | 8 |
| prereg_rank | `public_doc_0108::c0` | rightpad64 | 682 | 715 | ` ###` | 9 |
| prereg_rank | `public_doc_0108::c0` | leftpad64 | 682 | 715 | `###` | 8 |
| prereg_rank | `public_doc_0108::c1` | batchone_no_padding | 641 | 641 | `###` | 8 |
| prereg_rank | `public_doc_0108::c1` | rightpad64 | 641 | 715 | ` ###` | 9 |
| prereg_rank | `public_doc_0108::c1` | leftpad64 | 641 | 715 | `###` | 8 |
| prereg_rank | `public_doc_0108::c2` | batchone_no_padding | 561 | 561 | `###` | 8 |
| prereg_rank | `public_doc_0108::c2` | rightpad64 | 561 | 715 | ` ###` | 9 |
| prereg_rank | `public_doc_0108::c2` | leftpad64 | 561 | 715 | `###` | 8 |
| prereg_rank | `public_doc_0109::c0` | batchone_no_padding | 440 | 440 | `###` | 7 |
| prereg_rank | `public_doc_0109::c0` | rightpad64 | 440 | 715 | ` ###` | 7 |
| prereg_rank | `public_doc_0109::c0` | leftpad64 | 440 | 715 | `###` | 7 |
| prereg_rank | `public_doc_0110::c0` | batchone_no_padding | 468 | 468 | `###` | 7 |
| prereg_rank | `public_doc_0110::c0` | rightpad64 | 468 | 840 | ` ###` | 7 |
| prereg_rank | `public_doc_0110::c0` | leftpad64 | 468 | 840 | `###` | 7 |
| prereg_rank | `public_doc_0111::c0` | batchone_no_padding | 657 | 657 | `###` | 6 |
| prereg_rank | `public_doc_0111::c0` | rightpad64 | 657 | 840 | ` ###` | 4 |
| prereg_rank | `public_doc_0111::c0` | leftpad64 | 657 | 840 | `###` | 6 |
| prereg_rank | `public_doc_0111::c1` | batchone_no_padding | 549 | 549 | `###` | 6 |
| prereg_rank | `public_doc_0111::c1` | rightpad64 | 549 | 840 | ` ###` | 4 |
| prereg_rank | `public_doc_0111::c1` | leftpad64 | 549 | 840 | `###` | 6 |
| prereg_rank | `public_doc_0112::c0` | batchone_no_padding | 660 | 660 | `###` | 12 |
| prereg_rank | `public_doc_0112::c0` | rightpad64 | 660 | 715 | ` ###` | 12 |
| prereg_rank | `public_doc_0112::c0` | leftpad64 | 660 | 715 | `###` | 12 |
| prereg_rank | `public_doc_0112::c1` | batchone_no_padding | 316 | 316 | `###` | 12 |
| prereg_rank | `public_doc_0112::c1` | rightpad64 | 316 | 715 | ` ###` | 12 |
| prereg_rank | `public_doc_0112::c1` | leftpad64 | 316 | 715 | `###` | 12 |
| prereg_rank | `public_doc_0113::c0` | batchone_no_padding | 697 | 697 | `###` | 13 |
| prereg_rank | `public_doc_0113::c0` | rightpad64 | 697 | 715 | `###` | 14 |
| prereg_rank | `public_doc_0113::c0` | leftpad64 | 697 | 715 | `###` | 13 |
| prereg_rank | `public_doc_0113::c1` | batchone_no_padding | 315 | 315 | `###` | 13 |
| prereg_rank | `public_doc_0113::c1` | rightpad64 | 315 | 715 | ` ###` | 14 |
| prereg_rank | `public_doc_0113::c1` | leftpad64 | 315 | 715 | `###` | 13 |
| prereg_rank | `public_doc_0068::c0` | batchone_no_padding | 489 | 489 | `###` | 4 |
| prereg_rank | `public_doc_0068::c0` | rightpad64 | 489 | 840 | ` ###` | 4 |
| prereg_rank | `public_doc_0068::c0` | leftpad64 | 489 | 840 | `###` | 4 |
| prereg_rank | `public_doc_0114::c0` | batchone_no_padding | 590 | 590 | `###` | 12 |
| prereg_rank | `public_doc_0114::c0` | rightpad64 | 590 | 715 | ` ###` | 12 |
| prereg_rank | `public_doc_0114::c0` | leftpad64 | 590 | 715 | `###` | 12 |
| prereg_rank | `public_doc_0115::c0` | batchone_no_padding | 657 | 657 | `###` | 18 |
| prereg_rank | `public_doc_0115::c0` | rightpad64 | 657 | 840 | ` ###` | 18 |
| prereg_rank | `public_doc_0115::c0` | leftpad64 | 657 | 840 | `###` | 18 |
| prereg_rank | `public_doc_0115::c1` | batchone_no_padding | 543 | 543 | `###` | 18 |
| prereg_rank | `public_doc_0115::c1` | rightpad64 | 543 | 840 | ` ###` | 18 |
| prereg_rank | `public_doc_0115::c1` | leftpad64 | 543 | 840 | `###` | 18 |
| prereg_rank | `public_doc_0067::c0` | batchone_no_padding | 635 | 635 | `###` | 20 |
| prereg_rank | `public_doc_0067::c0` | rightpad64 | 635 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0067::c0` | leftpad64 | 635 | 840 | `###` | 20 |
| prereg_rank | `public_doc_0067::c1` | batchone_no_padding | 730 | 730 | `###` | 20 |
| prereg_rank | `public_doc_0067::c1` | rightpad64 | 730 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0067::c1` | leftpad64 | 730 | 840 | `###` | 20 |
| prereg_rank | `public_doc_0067::c2` | batchone_no_padding | 591 | 591 | `###` | 20 |
| prereg_rank | `public_doc_0067::c2` | rightpad64 | 591 | 840 | ` ###` | 12 |
| prereg_rank | `public_doc_0067::c2` | leftpad64 | 591 | 840 | `###` | 20 |
