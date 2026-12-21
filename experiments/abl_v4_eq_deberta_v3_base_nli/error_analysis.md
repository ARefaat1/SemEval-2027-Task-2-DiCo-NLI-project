# Error Analysis: `abl_v4_eq_deberta_v3_base_nli`

## 1. Overall Official Metrics

- **Weighted F1**: 0.8552
- **Macro F1**: 0.8359
- **Accuracy**: 0.8576 (566/660)
- **SoftCons**: 0.9603 (266/277)
- **HardCons**: 0.9025 (250/277)

## 2. Per-Label Breakdown

| Label | Support | Predicted | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 174 | 192 | 0.8125 | 0.8966 | 0.8525 |
| `FORWARD_ENTAILMENT` | 190 | 189 | 0.9101 | 0.9053 | 0.9077 |
| `BACKWARD_ENTAILMENT` | 190 | 191 | 0.9005 | 0.9053 | 0.9029 |
| `NEGATIVE_OTHER` | 106 | 88 | 0.7500 | 0.6226 | 0.6804 |

## 3. Confusion Matrix (Rows=Gold, Cols=Pred)

| Gold \\ Pred | EQUIVALENCE | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
| :--- | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 156 | 5 | 5 | 8 |
| `FORWARD_ENTAILMENT` | 10 | 172 | 1 | 7 |
| `BACKWARD_ENTAILMENT` | 10 | 1 | 172 | 7 |
| `NEGATIVE_OTHER` | 16 | 11 | 13 | 66 |

## 4. Error Characteristics (94 total misclassified rows)

- Mean Jaccard similarity: correct=0.355 vs error=0.276
- Mean |word_len_diff|: correct=1.11 vs error=0.87

### Top Confusion Pairs

| Gold | Predicted | Count |
| :--- | :--- | ---: |
| `NEGATIVE_OTHER` | `EQUIVALENCE` | 16 |
| `NEGATIVE_OTHER` | `BACKWARD_ENTAILMENT` | 13 |
| `NEGATIVE_OTHER` | `FORWARD_ENTAILMENT` | 11 |
| `BACKWARD_ENTAILMENT` | `EQUIVALENCE` | 10 |
| `FORWARD_ENTAILMENT` | `EQUIVALENCE` | 10 |
| `EQUIVALENCE` | `NEGATIVE_OTHER` | 8 |
| `BACKWARD_ENTAILMENT` | `NEGATIVE_OTHER` | 7 |
| `FORWARD_ENTAILMENT` | `NEGATIVE_OTHER` | 7 |
| `EQUIVALENCE` | `FORWARD_ENTAILMENT` | 5 |
| `EQUIVALENCE` | `BACKWARD_ENTAILMENT` | 5 |
| `BACKWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` | 1 |
| `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` | 1 |

## 5. Qualitative Failure Examples

### `NEGATIVE_OTHER` -> `EQUIVALENCE`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| Opens | begins operation | `dico_phrasis_0002242__en-en__original` |
| 's integration | to join | `dico_phrasis_0002463__en-en__original` |
| Super typhoon | Most powerful typhoon | `dico_phrasis_0002492__en-en__original` |
| Two young children | Two small children | `dico_phrasis_0002560__en-en__original` |
| on the shore | on beside the beach | `dico_phrasis_0002613__en-en__original` |

### `NEGATIVE_OTHER` -> `BACKWARD_ENTAILMENT`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| on Syria abuse | on Syrian chemical arms | `dico_phrasis_0001979__en-en__original` |
| with a dining room | with large sofas and a dining table | `dico_phrasis_0002314__en-en__original` |
| with Monaco win | despite Monaco win | `dico_phrasis_0002383__en-en__original` |
| over child | over daughter | `dico_phrasis_0002436__en-en__original` |
| 38 | to 39 | `dico_phrasis_0002486__en-en__original` |

### `NEGATIVE_OTHER` -> `FORWARD_ENTAILMENT`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| two people | 2 | `dico_phrasis_0002244__en-en__original` |
| Muslim Brotherhood Supreme Guide | Muslim Brotherhood group | `dico_phrasis_0002251__en-en__original` |
| on a runway | close to the ground | `dico_phrasis_0002300__en-en__original` |
| in Canada Oil Train Explosion | in Canada train crash | `dico_phrasis_0002406__en-en__original` |
| Southern Italy Coach Crash | in Italy coach crash | `dico_phrasis_0002487__en-en__original` |

### `BACKWARD_ENTAILMENT` -> `EQUIVALENCE`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| march of anger | of all Rage rallies | `dico_phrasis_0000018__en-en__original` |
| as his security adviser | as national security adviser | `dico_phrasis_0000087__en-en__original` |
| at a pool | in front of a pool | `dico_phrasis_0000141__en-en__original` |
| to speak | to deliver statement | `dico_phrasis_0000375__en-en__original` |
| A black vehicle | A black car | `dico_phrasis_0000449__en-en__original` |

### `FORWARD_ENTAILMENT` -> `EQUIVALENCE`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| of all Rage rallies | march of anger | `dico_phrasis_0000018__en-en__flipped` |
| as national security adviser | as his security adviser | `dico_phrasis_0000087__en-en__flipped` |
| in front of a pool | at a pool | `dico_phrasis_0000141__en-en__flipped` |
| to deliver statement | to speak | `dico_phrasis_0000375__en-en__flipped` |
| A black car | A black vehicle | `dico_phrasis_0000449__en-en__flipped` |

### `EQUIVALENCE` -> `NEGATIVE_OTHER`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| to set out | to announce | `dico_phrasis_0000950__en-en__flipped` |
| to announce | to set out | `dico_phrasis_0000950__en-en__original` |
| after pro-Morsi protest | to pro-Morsi protests | `dico_phrasis_0000979__en-en__flipped` |
| to pro-Morsi protests | after pro-Morsi protest | `dico_phrasis_0000979__en-en__original` |
| A ginger and white cat | A orange and white cat | `dico_phrasis_0001103__en-en__flipped` |
