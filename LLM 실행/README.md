# 정답 풀이 KC 실험

저장소 루트에서 실행한다. 실제 호출에는 `openai`, `python-dotenv`와 `OPENAI_API_KEY`가 필요하다. 키는 환경 변수 또는 저장소 루트의 `.env`에서 읽는다.

```sh
python3 "LLM 실행/run.py" --dry-run
python3 "LLM 실행/run.py" --item-id 40770426 --version zero-shot
python3 "LLM 실행/run.py"
python3 "LLM 실행/run.py" --item-id-file "LLM 실행/결과/validation/validation.csv" --version cot-few-shot --repeat 3 --output-root "LLM 실행/결과/validation/validation_cot"
python3 "LLM 실행/run.py" --version cot-decomposition --output-root "LLM 실행/결과/Decomposed_results"
python3 "LLM 실행/결과/validation/validation_cot/compare_runs.py"
```

기본 실행은 `minor_name`이 「6. 유리수의 덧셈과 뺄셈의 혼합 계산」인 문항에 `zero-shot`, `few-shot`, `cot`, `decomposition`을 각각 적용한다. `cot-few-shot`은 Few-shot 예시와 Cot 단계별 풀이 지침을 함께 적용한다. `cot-decomposition`은 `prompt.md`의 5개 TASK를 순차 처리하며 Task마다 새 API 요청을 보낸다. 따라서 문항당 최대 5회 호출(166문항이면 최대 830회)이고, 중간 Task가 실패하면 그 문항의 후속 Task는 건너뛰고 오류를 기록한다. `--item-id`와 `--version`은 반복 지정할 수 있으며, `--item-id`도 이 소단원 안에서만 선택할 수 있다. 실행 시 공통 프롬프트 뒤에 해당 버전의 상세 프롬프트를 붙인다. 상세 프롬프트는 공통 규칙 안에서 풀이 검토 방법을 지정한다. Few-shot 예시는 실험 데이터와 별도로 만든 문항이다. 모든 버전의 최종 응답은 `kc_ids` 목록 하나다. 모델은 `gpt-6-luna`, `temperature=0.0`, `reasoning.effort=none`으로 고정한다. API 호출 제한 시간은 60초이며 SDK 재시도는 끈다.

`분석 데이터/문항.csv`의 `item_id`, `question_text`, `question_image_description`, `knowledge_name`을 사용한다. `answer_expected_vectors`의 객관식 정답 기호를 `option_1`~`option_5` 또는 본문 표·문항 그림 설명에 연결한다. 단답형은 허용 정답 벡터를 전달한다. KC 후보는 `결과/validation/kc_dictionary.csv`에서만 읽으며, 해당 파일의 ID, 한글 이름, 지식명, 영문 정의를 전달한다. 이 파일이 없거나 형식이 맞지 않으면 다른 사전으로 대체하지 않고 오류로 종료한다. 해설 열과 원본 PNG는 모델 입력에서 제외한다.

실행마다 `LLM 실행/결과/` 아래에 새 폴더를 만든다. `kc_results.csv`에는 `item_id,prompt_version,kc_ids`가 들어가며, 예를 들어 `KC-E246|KC-E247|KC-E246`처럼 순서와 반복을 보존한다. 정상 빈 배열은 빈 셀이 있는 행으로 기록한다. 미확정 정답키, 선지 매핑 실패, 호출 및 응답 오류는 `errors.csv`에 기록한다. 오류가 한 건이라도 있으면 남은 조합을 처리한 뒤 종료 코드 1을 반환한다. `--dry-run`은 입력과 오류 목록을 확인하며 결과 CSV에는 헤더만 쓴다.
