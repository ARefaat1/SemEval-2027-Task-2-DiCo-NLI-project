# Error Analysis: `ens_cv5_slsqp_check`

## 1. Overall Official Metrics

- **Weighted F1**: 0.8639
- **Macro F1**: 0.8435
- **Accuracy**: 0.8667 (572/660)
- **SoftCons**: 0.9603 (266/277)
- **HardCons**: 0.9134 (253/277)

## 2. Per-Label Breakdown

| Label | Support | Predicted | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 174 | 185 | 0.8324 | 0.8851 | 0.8579 |
| `FORWARD_ENTAILMENT` | 190 | 192 | 0.9167 | 0.9263 | 0.9215 |
| `BACKWARD_ENTAILMENT` | 190 | 195 | 0.9026 | 0.9263 | 0.9143 |
| `NEGATIVE_OTHER` | 106 | 88 | 0.7500 | 0.6226 | 0.6804 |

## 3. Confusion Matrix (Rows=Gold, Cols=Pred)

| Gold \\ Pred | EQUIVALENCE | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
| :--- | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 154 | 5 | 5 | 10 |
| `FORWARD_ENTAILMENT` | 7 | 176 | 1 | 6 |
| `BACKWARD_ENTAILMENT` | 7 | 1 | 176 | 6 |
| `NEGATIVE_OTHER` | 17 | 10 | 13 | 66 |

## 4. Error Characteristics (88 total misclassified rows)

- Mean Jaccard similarity: correct=0.355 vs error=0.272
- Mean |word_len_diff|: correct=1.13 vs error=0.74

### Top Confusion Pairs

| Gold | Predicted | Count |
| :--- | :--- | ---: |
| `NEGATIVE_OTHER` | `EQUIVALENCE` | 17 |
| `NEGATIVE_OTHER` | `BACKWARD_ENTAILMENT` | 13 |
| `NEGATIVE_OTHER` | `FORWARD_ENTAILMENT` | 10 |
| `EQUIVALENCE` | `NEGATIVE_OTHER` | 10 |
| `FORWARD_ENTAILMENT` | `EQUIVALENCE` | 7 |
| `BACKWARD_ENTAILMENT` | `EQUIVALENCE` | 7 |
| `BACKWARD_ENTAILMENT` | `NEGATIVE_OTHER` | 6 |
| `FORWARD_ENTAILMENT` | `NEGATIVE_OTHER` | 6 |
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
| Russia Pulled Back | of Russian Withdrawal | `dico_phrasis_0002493__en-en__original` |
| Two young children | Two small children | `dico_phrasis_0002560__en-en__original` |
| shaving | is carving | `dico_phrasis_0002567__en-en__original` |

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
| to Cardinals | Vatican | `dico_phrasis_0002188__en-en__original` |
| two people | 2 | `dico_phrasis_0002244__en-en__original` |
| Muslim Brotherhood Supreme Guide | Muslim Brotherhood group | `dico_phrasis_0002251__en-en__original` |
| on a runway | close to the ground | `dico_phrasis_0002300__en-en__original` |
| in Canada Oil Train Explosion | in Canada train crash | `dico_phrasis_0002406__en-en__original` |

### `EQUIVALENCE` -> `NEGATIVE_OTHER`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| on a beach | at a shoreline | `dico_phrasis_0000811__en-en__flipped` |
| at a shoreline | on a beach | `dico_phrasis_0000811__en-en__original` |
| over police crackdown | over police violence | `dico_phrasis_0000948__en-en__flipped` |
| over police violence | over police crackdown | `dico_phrasis_0000948__en-en__original` |
| after pro-Morsi protest | to pro-Morsi protests | `dico_phrasis_0000979__en-en__flipped` |

### `FORWARD_ENTAILMENT` -> `EQUIVALENCE`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| a chocolate bar | a candy bar | `dico_phrasis_0000198__en-en__flipped` |
| to deliver statement | to speak | `dico_phrasis_0000375__en-en__flipped` |
| A black car | A black vehicle | `dico_phrasis_0000449__en-en__flipped` |
| inside a cow-schemed , fur-covered dome | inside and black and white furry enclosure | `dico_phrasis_0000499__en-en__flipped` |
| Two Asian men and Asian woman | Two Asian men and a woman | `dico_phrasis_0001505__en-en__original` |

### `BACKWARD_ENTAILMENT` -> `EQUIVALENCE`

| `text1` | `text2` | `instance_id` |
| :--- | :--- | :--- |
| a candy bar | a chocolate bar | `dico_phrasis_0000198__en-en__original` |
| to speak | to deliver statement | `dico_phrasis_0000375__en-en__original` |
| A black vehicle | A black car | `dico_phrasis_0000449__en-en__original` |
| inside and black and white furry enclosure | inside a cow-schemed , fur-covered dome | `dico_phrasis_0000499__en-en__original` |
| Two Asian men and a woman | Two Asian men and Asian woman | `dico_phrasis_0001505__en-en__flipped` |
