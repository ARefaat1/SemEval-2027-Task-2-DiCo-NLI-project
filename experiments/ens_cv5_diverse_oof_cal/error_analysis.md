# Error Analysis: `ens_cv5_diverse_oof_cal`

## 1. Overall Official Metrics

- **Weighted F1**: 0.8467
- **Macro F1**: 0.8238
- **Accuracy**: 0.8515 (562/660)
- **SoftCons**: 0.9603 (266/277)
- **HardCons**: 0.9061 (251/277)

## 2. Per-Label Breakdown

| Label | Support | Predicted | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 174 | 174 | 0.8506 | 0.8506 | 0.8506 |
| `FORWARD_ENTAILMENT` | 190 | 200 | 0.8850 | 0.9316 | 0.9077 |
| `BACKWARD_ENTAILMENT` | 190 | 204 | 0.8676 | 0.9316 | 0.8985 |
| `NEGATIVE_OTHER` | 106 | 82 | 0.7317 | 0.5660 | 0.6383 |

## 3. Confusion Matrix (Rows=Gold, Cols=Pred)

| Gold \\ Pred | EQUIVALENCE | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
| :--- | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 148 | 7 | 7 | 12 |
| `FORWARD_ENTAILMENT` | 6 | 177 | 2 | 5 |
| `BACKWARD_ENTAILMENT` | 6 | 2 | 177 | 5 |
| `NEGATIVE_OTHER` | 14 | 14 | 18 | 60 |

## 4. Error Characteristics (98 total misclassified rows)

- Mean Jaccard similarity: correct=0.358 vs error=0.266
- Mean |word_len_diff|: correct=1.12 vs error=0.82

### Top Confusion Pairs

| Gold | Predicted | Count |
| :--- | :--- | ---: |
| `NEGATIVE_OTHER` | `BACKWARD_ENTAILMENT` | 18 |
| `NEGATIVE_OTHER` | `EQUIVALENCE` | 14 |
| `NEGATIVE_OTHER` | `FORWARD_ENTAILMENT` | 14 |
| `EQUIVALENCE` | `NEGATIVE_OTHER` | 12 |
| `EQUIVALENCE` | `FORWARD_ENTAILMENT` | 7 |
| `EQUIVALENCE` | `BACKWARD_ENTAILMENT` | 7 |
| `BACKWARD_ENTAILMENT` | `EQUIVALENCE` | 6 |
| `FORWARD_ENTAILMENT` | `EQUIVALENCE` | 6 |
| `FORWARD_ENTAILMENT` | `NEGATIVE_OTHER` | 5 |
| `BACKWARD_ENTAILMENT` | `NEGATIVE_OTHER` | 5 |
| `BACKWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` | 2 |
| `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` | 2 |

## 5. Qualitative Failure Examples

### `NEGATIVE_OTHER` -> `BACKWARD_ENTAILMENT`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| on Syria abuse | on Syrian chemical arms | `dico_phrasis_0001979__en-en__original` |
| Afghans | Afghan District Governor | `dico_phrasis_0002152__en-en__original` |
| with a dining room | with large sofas and a dining table | `dico_phrasis_0002314__en-en__original` |
| with Monaco win | despite Monaco win | `dico_phrasis_0002383__en-en__original` |
| over child | over daughter | `dico_phrasis_0002436__en-en__original` |

### `NEGATIVE_OTHER` -> `EQUIVALENCE`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| Opens | begins operation | `dico_phrasis_0002242__en-en__original` |
| 's integration | to join | `dico_phrasis_0002463__en-en__original` |
| Super typhoon | Most powerful typhoon | `dico_phrasis_0002492__en-en__original` |
| Two young children | Two small children | `dico_phrasis_0002560__en-en__original` |
| on the shore | on beside the beach | `dico_phrasis_0002613__en-en__original` |

### `NEGATIVE_OTHER` -> `FORWARD_ENTAILMENT`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| to Cardinals | Vatican | `dico_phrasis_0002188__en-en__original` |
| two people | 2 | `dico_phrasis_0002244__en-en__original` |
| Muslim Brotherhood Supreme Guide | Muslim Brotherhood group | `dico_phrasis_0002251__en-en__original` |
| on a runway | close to the ground | `dico_phrasis_0002300__en-en__original` |
| in Canada Oil Train Explosion | in Canada train crash | `dico_phrasis_0002406__en-en__original` |

### `EQUIVALENCE` -> `NEGATIVE_OTHER`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| of bribing | to pay off | `dico_phrasis_0000711__en-en__flipped` |
| to pay off | of bribing | `dico_phrasis_0000711__en-en__original` |
| over police crackdown | over police violence | `dico_phrasis_0000948__en-en__flipped` |
| over police violence | over police crackdown | `dico_phrasis_0000948__en-en__original` |
| to set out | to announce | `dico_phrasis_0000950__en-en__flipped` |

### `EQUIVALENCE` -> `FORWARD_ENTAILMENT`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| over Bhutto murder | In Bhutto Death | `dico_phrasis_0000641__en-en__original` |
| Rabbi Ovadia Yosef | Ovadia Yosef | `dico_phrasis_0000721__en-en__flipped` |
| on a rocky seashore | on rocks next to water | `dico_phrasis_0000817__en-en__original` |
| within the country's newly adopted constitution | On New Constitution | `dico_phrasis_0000906__en-en__original` |
| for granting asylum | for asylum | `dico_phrasis_0001069__en-en__flipped` |

### `EQUIVALENCE` -> `BACKWARD_ENTAILMENT`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| In Bhutto Death | over Bhutto murder | `dico_phrasis_0000641__en-en__flipped` |
| Ovadia Yosef | Rabbi Ovadia Yosef | `dico_phrasis_0000721__en-en__original` |
| on rocks next to water | on a rocky seashore | `dico_phrasis_0000817__en-en__flipped` |
| On New Constitution | within the country's newly adopted constitution | `dico_phrasis_0000906__en-en__flipped` |
| for asylum | for granting asylum | `dico_phrasis_0001069__en-en__original` |
