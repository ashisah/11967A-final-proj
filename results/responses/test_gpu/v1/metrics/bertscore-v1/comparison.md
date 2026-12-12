# Held-out test BERTScore comparison

| System | Messages | Mean precision | Mean recall | Mean F1 | Mean per-intent F1 |
|---|---:|---:|---:|---:|---:|
| qwen15b/tfidf_specialists | 1020 | 0.980941 | 0.984213 | 0.982525 | 0.982371 |
| qwen15b/generalist | 1020 | 0.980137 | 0.983003 | 0.981518 | 0.981510 |
| qwen15b/guided_shots1 | 1020 | 0.872904 | 0.875575 | 0.874074 | 0.874364 |

All systems use the same 1,020 held-out test messages. F1 is reference similarity, not factual accuracy.
Paired 95% intervals are saved in paired_differences.csv. Human review remains pending.
