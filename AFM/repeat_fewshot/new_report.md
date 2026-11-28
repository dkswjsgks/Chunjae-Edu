# Few-shot AFM KC 하나씩 제거 실험 (문항 특성 포함)

## 요약

최근 AFM 실행과 같은 설정으로 Few-shot Q-matrix의 KC 48개를 각각 하나씩 제외해 48개 모델을 다시 학습·평가했다. 원본 48-KC 모델도 기준으로 포함해 총 49개 모델이며, 모든 모델이 동일한 고정 평가 응답 768건을 예측했다. 이번 실행은 난이도·변별도 one-hot 특성을 포함한다. 이전 `repeat_fewshot` 실험과 달리 이 두 문항 특성을 추가한 결과이므로, 이전 결과 파일은 덮어쓰지 않고 `new_` 접두사 파일로 구분했다.

원본 Few-shot 모델의 AUC는 **0.7334**, RMSE는 **0.4584**, Logloss는 **0.6093**이었다. KC 하나를 제외한 모델에서 AUC가 오른 경우는 23개, RMSE와 Logloss가 각각 낮아진 경우는 17개였다. 학생 단위 paired bootstrap의 비보정 95% 신뢰구간이 0을 포함하지 않은 제거 결과는 **KC-E423 하나**였다. 이 결과는 탐색적이며, 다중비교 보정은 적용하지 않았다.

## 데이터와 분할

- Q-matrix: [`qmat_fewshot.csv`](../../Q/qmat_fewshot.csv), KC 48개
- 공통 문항: 네 Q-matrix의 `item_id` 교집합 164개
- 고정 분할: [`new_attempt_split.csv`](./new_attempt_split.csv)
- 유효 응답: 3,694건
- 학습: 2,926건
- 평가: 768건, 정답 430건·오답 338건, 평가 학생 194명

이번 분할 파일을 Baseline 고정 split과 `attempt_id`, 학생, 문항, 완료 시각, 분할 라벨까지 대조해 동일함을 확인했다. 학습·평가 `attempt_id` 중복은 없고, 모든 평가 학생에게 평가 시작보다 앞선 학습 기록이 있다.

## 방법과 설정

원본 모델은 Few-shot KC 48개를 사용했다. 각 ablation 모델은 KC 하나만 제외하고 나머지 47개 KC를 유지했다. 제외된 KC가 필요한 연습 횟수 특성도 해당 모델의 축소 Q-matrix로 다시 계산했다. 난이도(easy, hard, medium)와 변별도(high, low, moderate, none)는 범주형 one-hot 특성 7개로 추가했으며, 모든 공통 문항에 두 라벨이 있었다.

AFM은 pooled `sklearn LogisticRegression`이며, 설정은 L2 정규화, `C=1`, `lbfgs`, `max_iter=300`, 절편 사용이다. 특성은 학생 ID one-hot, 현재 Q 값, `log1p(이전 연습 횟수) × Q`, 난이도 one-hot, 변별도 one-hot이다. 학습 응답의 연습 횟수에는 더 이른 완료 시각의 학습 응답만 포함하고 같은 시각 응답은 제외했다. 평가 연습 횟수는 학생별 평가 시작 전의 학습 기록으로 고정했으며, 평가 응답은 연습 횟수에 추가하지 않았다.

Δ는 각 KC 제거 모델의 지표에서 원본 모델의 지표를 뺀 값이다. AUC는 양수일수록, RMSE·Logloss는 음수일수록 제거 모델의 점수가 더 좋다. 신뢰구간은 평가 학생 194명을 복원추출하는 **학생 단위 paired bootstrap**으로 계산했다. 각 반복에서 동일한 학생 표본을 원본과 모든 제거 모델에 적용했다. 2,000회, 난수 시드 `20261125`, 단일 클래스 표본으로 건너뛴 반복 0회, percentile 95% 구간이다.

## 원본 모델 성능

| 평가 지표 | 값 |
|---|---:|
| AUC | 0.7334 |
| RMSE | 0.45836 |
| Logloss | 0.60926 |
| AIC* | 4,597.09 |
| BIC* | 9,872.68 |

## 주요 제거 결과

| 제거 KC | AUC | ΔAUC | ΔAUC 95% CI | ΔRMSE | ΔLogloss |
|---|---:|---:|---:|---:|---:|
| KC-E423 | 0.73408 | +0.000654 | [+0.000007, +0.001365] | −0.000241 | −0.000533 |
| KC-E264 | 0.73526 | +0.001830 | [−0.001761, +0.005602] | −0.001368 | −0.003037 |
| KC-E247 | 0.73111 | −0.002319 | [−0.005754, +0.001261] | +0.000872 | +0.001472 |
| KC-E246 | 0.73317 | −0.000255 | [−0.003149, +0.002740] | +0.000915 | +0.001622 |

KC-E264 제거가 AUC 상승폭과 RMSE·Logloss 감소폭에서 가장 컸다. 반대로 KC-E247 제거의 AUC 하락폭이 가장 컸다. AUC 신뢰구간 기준으로 0을 포함하지 않은 KC-E423의 결과는 AUC가 약간 상승한 경우이며, 구간의 하한이 0에 매우 가까워 다중비교 미보정이라는 점을 함께 고려해야 한다. 이 분석만으로 KC 삭제를 확정하거나 인과적으로 해석해서는 안 된다.

모든 KC별 AUC·RMSE·Logloss·AIC·BIC와 변화량 및 신뢰구간은 [`new_kc_ablation_metrics.csv`](./new_kc_ablation_metrics.csv)에 기록했다. AIC·BIC는 학습 데이터 로그우도와 명목상 파라미터 수를 사용한 근사치로, L2 정규화가 반영된 정확한 정보기준이 아니다.

## 검증 및 파일

- 원본 1개 + KC 제거 48개 = **49개 모델**
- 예측: 모델마다 평가 응답 768건씩, 총 **37,632행**
- 모델별 `attempt_id` 중복 없이 모든 평가 응답에 확률 생성
- 예측 확률이 모두 유한하고 0–1 범위
- 원본 Few-shot 예측은 난이도·변별도를 포함한 최신 AFM 저장 예측과 `attempt_id`, `y_true`, 확률 모두 일치
- 전체 실행 시간: 약 **8.18초** (bootstrap 포함)

산출물은 모두 `new_`로 시작한다.

- [`new_attempt_split.csv`](./new_attempt_split.csv): 고정 학습·평가 분할
- [`new_evaluation_predictions.csv`](./new_evaluation_predictions.csv): 49개 모델의 응답별 예측
- [`new_kc_ablation_metrics.csv`](./new_kc_ablation_metrics.csv): KC별 지표·차이·신뢰구간
- [`new_summary.json`](./new_summary.json): 설정, 입력, 실행 요약, 검증 내역
- 실행 코드: [`run_afm_leave_one_kc_out.py`](../run_afm_leave_one_kc_out.py)
