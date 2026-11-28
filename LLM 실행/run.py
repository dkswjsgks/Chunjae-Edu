"""문항 정답 풀이의 KC를 프롬프트 버전별로 추출한다."""

import argparse
import csv
import getpass
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KC_DICTIONARY = HERE / "결과" / "validation" / "kc_dictionary.csv"
MODEL = "gpt-6-luna"
MINOR_NAME = "6. 유리수의 덧셈과 뺄셈의 혼합 계산"
REQUEST_TIMEOUT_SECONDS = 60.0
DECOMPOSITION_VERSION = "cot-decomposition"
DECOMPOSITION_TASK_COUNT = 5
VERSIONS = ("zero-shot", "few-shot", "cot", "decomposition")
COMBINED_PROMPTS = {
    "cot-few-shot": ("few-shot", "cot"),
    DECOMPOSITION_VERSION: ("cot", "decomposition"),
}
SUPPORTED_VERSIONS = (*VERSIONS, *COMBINED_PROMPTS)
LABELS = "①②③④⑤"
RESULT_FIELDS = ("item_id", "prompt_version", "kc_ids")
ERROR_FIELDS = ("item_id", "prompt_version", "stage", "error")


class InvalidKCResponse(ValueError):
    """모델 호출은 반환됐지만 요청한 KC 목록을 얻지 못했다."""


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_prompt_sections():
    source = (HERE / "prompt.md").read_text(encoding="utf-8")
    sections = re.split(r"(?m)^## (.+)\n", source)
    prompts = dict(zip(sections[1::2], (part.strip() for part in sections[2::2])))
    missing = [name for name in ("공통", *VERSIONS) if not prompts.get(name)]
    if missing:
        raise ValueError(f"prompt.md에 내용이 필요한 섹션: {', '.join(missing)}")
    return prompts


def load_prompts():
    prompts = load_prompt_sections()
    common = prompts["공통"]
    result = {
        version: f"{common}\n\n{prompts[version]}"
        for version in VERSIONS
    }
    result.update({
        version: f"{common}\n\n" + "\n\n".join(prompts[part] for part in parts)
        for version, parts in COMBINED_PROMPTS.items()
    })
    return result


def load_decomposition_task_prompts():
    sections = load_prompt_sections()
    decomposition = sections["decomposition"]
    try:
        instructions, examples = decomposition.split("\nExamples\n", 1)
    except ValueError as exc:
        raise ValueError("decomposition 프롬프트에 Examples 섹션이 없습니다.") from exc

    task_matches = list(re.finditer(r"(?m)^TASK ([1-5])\. (.+)$", instructions))
    if [int(match[1]) for match in task_matches] != list(range(1, DECOMPOSITION_TASK_COUNT + 1)):
        raise ValueError("decomposition 프롬프트에는 TASK 1부터 TASK 5까지가 필요합니다.")
    shared_instructions = instructions[:task_matches[0].start()].strip()
    task_sections = {}
    for index, match in enumerate(task_matches):
        end = task_matches[index + 1].start() if index + 1 < len(task_matches) else len(instructions)
        task_sections[int(match[1])] = (match[2], instructions[match.end():end].strip())

    cot_instructions = sections["cot"].split("\nExample 1 —", 1)[0]
    cot_matches = list(re.finditer(r"(?m)^STEP ([1-5])\. (.+)$", cot_instructions))
    if [int(match[1]) for match in cot_matches] != list(range(1, 6)):
        raise ValueError("cot 프롬프트에는 STEP 1부터 STEP 5까지가 필요합니다.")
    cot_steps = {}
    for index, match in enumerate(cot_matches):
        end = cot_matches[index + 1].start() if index + 1 < len(cot_matches) else len(cot_instructions)
        cot_steps[int(match[1])] = f"STEP {match[1]}. {match[2]}\n{cot_instructions[match.end():end].strip()}"

    example_matches = list(re.finditer(r"(?m)^Example (\d+) — (.+)$", examples))
    if not example_matches:
        raise ValueError("decomposition 프롬프트에서 task 예시를 찾을 수 없습니다.")
    examples_by_task = {task: [] for task in range(1, DECOMPOSITION_TASK_COUNT + 1)}
    for index, example_match in enumerate(example_matches):
        end = example_matches[index + 1].start() if index + 1 < len(example_matches) else len(examples)
        example = examples[example_match.end():end]
        outputs = list(re.finditer(r"(?m)^TASK ([1-5]) 산출물\s*$", example))
        if [int(match[1]) for match in outputs] != list(range(1, DECOMPOSITION_TASK_COUNT + 1)):
            raise ValueError(f"decomposition 예시 {example_match[1]}에 TASK 산출물이 빠져 있습니다.")
        context = example[:outputs[0].start()].strip()
        for task_index, output_match in enumerate(outputs):
            output_end = outputs[task_index + 1].start() if task_index + 1 < len(outputs) else len(example)
            output = example[output_match.end():output_end].strip()
            examples_by_task[int(output_match[1])].append(
                f"Example {example_match[1]} — {example_match[2]}\n"
                f"{context}\nTASK {output_match[1]} 산출물\n{output}"
            )

    cot_steps_by_task = {1: (2,), 2: (1,), 3: (3,), 4: (), 5: (4, 5)}
    stage_prompts = []
    for task_index in range(1, DECOMPOSITION_TASK_COUNT + 1):
        title, task_instructions = task_sections[task_index]
        cot_guidance = "\n\n".join(cot_steps[step] for step in cot_steps_by_task[task_index])
        if task_index == 4:
            cot_guidance = (
                "CoT 지침: 선택된 풀이의 각 단계를 순서대로 살펴보고, "
                "각 단계에서 수행되는 수학적 기능을 식별하라. "
                "이 Task에서는 KC 사전이나 KC ID를 참조하지 마라."
            )
        task_examples = "\n\n".join(examples_by_task[task_index])
        output_rule = (
            "이번 호출에서는 이 Task만 수행하고, 이전 Task 산출물을 입력으로 활용하라. "
            "후속 Task를 미리 수행하지 말고, 이 Task의 산출물만 반환하라. kc_ids를 출력하지 마라."
            if task_index < DECOMPOSITION_TASK_COUNT else
            "이번 호출에서는 Task 5만 수행하라. 이전 Task의 산출물과 입력된 KC 사전을 사용하고, "
            "최종 응답은 kc_ids JSON 객체 하나만 반환하라."
        )
        stage_prompts.append(
            f"{sections['공통']}\n\n{shared_instructions}\n\n{cot_guidance}\n\n"
            f"TASK {task_index}. {title}\n{task_instructions}\n\n"
            f"Task {task_index} 예시\n{task_examples}\n\n{output_rule}"
        )
    return stage_prompts


def inline_options(text, description):
    options = {}
    # 자유 선지형 문항의 LaTeX 배열에서 기호가 첫 열인 행을 읽는다.
    for row in re.split(r"\\\\|\n", text):
        match = re.match(rf"\s*([{LABELS}])\s*&\s*(.*)", row)
        if match:
            label, cells = match.groups()
            cells = [cell.strip() for cell in re.split(r"(?<!\\)&", cells)]
            if any(cell not in ("", "{}") for cell in cells):
                options[label] = " / ".join(cells)

    # 그림 선지가 표에 빈칸으로 놓인 경우 문항 이미지 설명에서 선지별 설명을 찾는다.
    labels = list(re.finditer(rf"(?<![{LABELS}~～–-])([{LABELS}])(?![{LABELS}~～–-])", description))
    for match, end in zip(labels, [match.start() for match in labels[1:]] + [len(description)]):
        detail = description[match.end():end].strip(" \t\n:：,;")
        if detail and match[1] not in options:
            options[match[1]] = detail
    return options


def choice_label(token):
    if len(token) == 1 and token in LABELS:
        return token
    match = re.fullmatch(r"(?:\(([1-5])\)|([1-5])(?:[.)]|번)?)", token)
    if match:
        return LABELS[int(match[1] or match[2]) - 1]
    return token


def build_input(item):
    status = item["answer_key_status"]
    if status in {"blocked_source_defect", "unresolved"}:
        raise ValueError(f"정답키 미확정 ({status})")
    text = item["question_text"].strip()
    if not text:
        raise ValueError("문항 본문이 비어 있음")
    description = item["question_image_description"].strip()
    question = {"본문": text}
    if description:
        question["문항 그림 설명"] = description

    vectors = json.loads(item["answer_expected_vectors"])
    if not vectors or not all(
        isinstance(vector, list) and vector
        and all(isinstance(token, str) and token.strip() for token in vector)
        for vector in vectors
    ):
        raise ValueError("유효한 정답 벡터가 없음")
    payload = {"문항 내용": question, "토픽 지식 단원명": item["knowledge_name"]}
    options = {
        label: value
        for index, label in enumerate(LABELS, 1)
        if (value := item[f"option_{index}"].strip())
    }
    if item["item_form"] == "자유 선지형":
        options = {**inline_options(text, description), **options}
    if options or item["item_form"] in {"5지 선택", "자유 선지형"}:
        question["선지"] = options
        choices = []
        for vector in vectors:
            answer = []
            for token in vector:
                label = choice_label(token.strip())
                if label not in options:
                    raise ValueError(f"정답 선지 {label!r}의 내용을 문항 CSV에서 찾을 수 없음")
                answer.append({"기호": label, "내용": options[label]})
            choices.append(answer)
        payload["정답 선지"] = choices[0] if len(choices) == 1 else {"허용 조합": choices}
    else:
        question["답 입력 방식"] = "순서 무관" if item["answer_mode"] == "unordered" else "순서대로"
        payload["정답값 후보"] = vectors
    return payload


def load_dictionary():
    """유일한 실행 후보 사전인 kc_dictionary.csv를 불러온다."""
    fields = ("kc_id", "kc_name_ko", "knowledge_name", "construct_name_en")
    if not KC_DICTIONARY.is_file():
        raise FileNotFoundError(f"KC 사전 파일을 찾을 수 없습니다: {KC_DICTIONARY}")
    rows = read_csv(KC_DICTIONARY)
    if not rows:
        raise ValueError(f"KC 사전 파일에 데이터가 없습니다: {KC_DICTIONARY}")
    missing_fields = set(fields) - rows[0].keys()
    if missing_fields:
        raise ValueError(f"KC 사전에 필요한 열이 없습니다: {', '.join(sorted(missing_fields))}")
    dictionary = [
        {field: row[field] for field in fields}
        for row in rows
    ]
    ids = {row["kc_id"] for row in dictionary}
    if not ids or len(ids) != len(dictionary) or any(not kc or "|" in kc for kc in ids):
        raise ValueError(f"KC 사전에 비어 있거나, 중복되거나, |를 포함한 ID가 있습니다: {KC_DICTIONARY}")
    return dictionary, ids


def output_format(ids):
    return {
        "type": "json_schema",
        "name": "solution_kcs",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"kc_ids": {"type": "array", "items": {"type": "string", "enum": sorted(ids)}}},
            "required": ["kc_ids"],
            "additionalProperties": False,
        },
    }


def request_kcs(client, prompt, payload, fmt, ids):
    """문항·버전 한 쌍당 한 번 호출한다. 후보 검토는 이 호출 안에서 수행한다."""
    response = client.responses.create(
        model=MODEL,
        temperature=0.0,
        reasoning={"effort": "none"},
        store=False,
        input=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        text={"format": fmt},
    )
    if response.status != "completed":
        raise InvalidKCResponse(f"응답 미완료 ({response.status})")
    if not response.output_text:
        raise InvalidKCResponse("구조화 출력 없음 (응답 거절 또는 빈 응답)")
    try:
        result = json.loads(response.output_text)
    except json.JSONDecodeError as exc:
        raise InvalidKCResponse("응답을 JSON 객체로 읽을 수 없음") from exc
    if not isinstance(result, dict) or set(result) != {"kc_ids"}:
        raise InvalidKCResponse("응답에 kc_ids 필드 하나가 필요함")
    kc_ids = result["kc_ids"]
    if not isinstance(kc_ids, list) or any(not isinstance(kc, str) or kc not in ids for kc in kc_ids):
        raise InvalidKCResponse("kc_ids가 사전에 등록된 ID의 문자열 배열이 아님")
    return kc_ids


def request_task_output(client, prompt, payload):
    response = client.responses.create(
        model=MODEL,
        temperature=0.0,
        reasoning={"effort": "none"},
        store=False,
        input=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    if response.status != "completed":
        raise InvalidKCResponse(f"응답 미완료 ({response.status})")
    if not response.output_text or not response.output_text.strip():
        raise InvalidKCResponse("중간 Task 산출물이 비어 있음")
    return response.output_text.strip()


def format_duration(seconds):
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}시간 {minutes}분"
    if minutes:
        return f"{minutes}분 {seconds}초"
    return f"{seconds}초"


def run(items, prompts, dictionary, ids, output_dir, client=None,
        decomposition_task_prompts=None):
    successes = errors = 0
    completed_calls = 0
    started_at = time.monotonic()
    total_calls = 0
    for item in items:
        try:
            build_input(item)
        except ValueError:
            continue
        total_calls += sum(
            DECOMPOSITION_TASK_COUNT if version == DECOMPOSITION_VERSION else 1
            for version in prompts
        )
    if client is not None:
        eta = "첫 API 응답 후 계산" if total_calls else "0초"
        print(f"[진행] API 0/{total_calls}회 | 예상 잔여 시간: {eta}", flush=True)
    else:
        print(f"[dry-run] 예정 API {total_calls}회", flush=True)

    def advance_progress():
        nonlocal completed_calls
        completed_calls += 1
        if client is not None and (
            completed_calls % 10 == 0 or completed_calls == total_calls
        ):
            elapsed = time.monotonic() - started_at
            remaining = elapsed / completed_calls * (total_calls - completed_calls)
            print(
                f"[진행] API {completed_calls}/{total_calls}회 | "
                f"경과 {format_duration(elapsed)} | "
                f"예상 잔여 {format_duration(remaining)} | "
                f"성공 {successes}건, 오류 {errors}건",
                flush=True,
            )

    fmt = output_format(ids)
    with (
        (output_dir / "kc_results.csv").open("x", encoding="utf-8-sig", newline="") as result_file,
        (output_dir / "errors.csv").open("x", encoding="utf-8-sig", newline="") as error_file,
    ):
        results = csv.DictWriter(result_file, fieldnames=RESULT_FIELDS)
        failures = csv.DictWriter(error_file, fieldnames=ERROR_FIELDS)
        results.writeheader()
        failures.writeheader()
        for item in items:
            try:
                payload = build_input(item)
            except ValueError as exc:
                for version in prompts:
                    failures.writerow(dict(item_id=item["item_id"], prompt_version=version,
                                           stage="input", error=str(exc)))
                    errors += 1
                error_file.flush()
                continue
            for version, prompt in prompts.items():
                row = dict(item_id=item["item_id"], prompt_version=version)
                if client is None:
                    successes += 1
                    continue
                if version == DECOMPOSITION_VERSION:
                    if (
                        not decomposition_task_prompts
                        or len(decomposition_task_prompts) != DECOMPOSITION_TASK_COUNT
                    ):
                        raise ValueError("cot-decomposition에는 TASK 1~5 프롬프트가 필요합니다.")
                    task_outputs = []
                    for task_number, task_prompt in enumerate(decomposition_task_prompts, start=1):
                        task_payload = dict(payload)
                        if task_outputs:
                            task_payload["이전 Task 산출물"] = [
                                {"task": index, "output": output}
                                for index, output in enumerate(task_outputs, start=1)
                            ]
                        if task_number == DECOMPOSITION_TASK_COUNT:
                            task_payload["KC 사전"] = dictionary
                        try:
                            if task_number == DECOMPOSITION_TASK_COUNT:
                                kc_ids = request_kcs(client, task_prompt, task_payload, fmt, ids)
                                results.writerow(dict(row, kc_ids="|".join(kc_ids)))
                                result_file.flush()
                                successes += 1
                            else:
                                task_outputs.append(
                                    request_task_output(client, task_prompt, task_payload)
                                )
                        except Exception as exc:
                            remaining_tasks = DECOMPOSITION_TASK_COUNT - task_number
                            error = f"{type(exc).__name__}: {exc}"
                            if remaining_tasks:
                                error += (
                                    f"; 선행 Task 실패로 후속 TASK "
                                    f"{task_number + 1}~{DECOMPOSITION_TASK_COUNT} 실행 생략"
                                )
                                total_calls -= remaining_tasks
                            failures.writerow(dict(row, stage=f"task-{task_number}", error=error))
                            error_file.flush()
                            errors += 1
                            advance_progress()
                            break
                        else:
                            advance_progress()
                    continue

                payload_with_dictionary = {**payload, "KC 사전": dictionary}
                try:
                    kc_ids = request_kcs(client, prompt, payload_with_dictionary, fmt, ids)
                except Exception as exc:
                    failures.writerow(dict(row, stage="response" if isinstance(exc, InvalidKCResponse) else "call",
                                           error=f"{type(exc).__name__}: {exc}"))
                    error_file.flush()
                    errors += 1
                else:
                    results.writerow(dict(row, kc_ids="|".join(kc_ids)))
                    result_file.flush()
                    successes += 1
                finally:
                    advance_progress()
    return successes, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item-id", action="append", help="실행할 문항 ID. 여러 번 지정할 수 있다.")
    parser.add_argument("--item-id-file", type=Path, help="item_id 열이 있는 CSV에서 실행할 문항을 읽는다.")
    parser.add_argument("--version", action="append", choices=SUPPORTED_VERSIONS, help="실행할 버전. 기본은 전체.")
    parser.add_argument("--repeat", type=int, default=1, help="같은 입력을 반복 실행한다.")
    parser.add_argument("--output-root", type=Path, help="실행별 결과 폴더를 생성할 상위 폴더.")
    parser.add_argument("--dry-run", action="store_true", help="API 호출 없이 입력 연결을 검증한다.")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat는 1 이상이어야 합니다.")

    items = read_csv(ROOT / "분석 데이터" / "문항.csv")
    item_ids = {item["item_id"] for item in items}
    if "" in item_ids or len(item_ids) != len(items):
        parser.error("문항 CSV의 item_id에 빈 값 또는 중복이 있습니다.")
    items = [item for item in items if item["minor_name"] == MINOR_NAME]
    if not items:
        parser.error(f"소단원에 해당하는 문항이 없습니다: {MINOR_NAME}")
    requested_ids = list(args.item_id or [])
    if args.item_id_file:
        item_id_file = args.item_id_file
        if not item_id_file.is_absolute():
            item_id_file = ROOT / item_id_file
        sample_rows = read_csv(item_id_file)
        if not sample_rows or "item_id" not in sample_rows[0]:
            parser.error("--item-id-file에 item_id 열이 필요합니다.")
        file_ids = [row["item_id"] for row in sample_rows]
        if any(not item_id for item_id in file_ids) or len(set(file_ids)) != len(file_ids):
            parser.error("--item-id-file의 item_id에 빈 값 또는 중복이 있습니다.")
        requested_ids.extend(file_ids)
    if requested_ids:
        selected = set(requested_ids)
        if missing := selected - item_ids:
            parser.error(f"문항 CSV에 없는 item_id: {', '.join(sorted(missing))}")
        if outside_scope := selected - {item["item_id"] for item in items}:
            parser.error(f"실험 대상 소단원에 속하지 않는 item_id: {', '.join(sorted(outside_scope))}")
        items = [item for item in items if item["item_id"] in selected]
    prompts = {key: value for key, value in load_prompts().items() if key in (args.version or VERSIONS)}
    decomposition_task_prompts = (
        load_decomposition_task_prompts()
        if DECOMPOSITION_VERSION in prompts else None
    )
    dictionary, ids = load_dictionary()

    client = None
    if not args.dry_run:
        try:
            from dotenv import load_dotenv
            from openai import OpenAI
        except ImportError as exc:
            parser.error(
                "실행 전에 python3 -m pip install openai python-dotenv 를 실행하세요. "
                f"가져오기 오류: {exc}"
            )
        load_dotenv(ROOT / ".env")
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if sys.stdin.isatty():
            entered_key = getpass.getpass("OpenAI API key (Enter = configured key): ").strip()
            if entered_key:
                api_key = entered_key
        if not api_key:
            parser.error("OPENAI_API_KEY를 환경 변수나 저장소 루트의 .env에 설정하세요.")
        client = OpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
            api_key=api_key,
            max_retries=0,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    base = args.output_root or HERE / "결과"
    if not base.is_absolute():
        base = ROOT / base
    base.mkdir(parents=True, exist_ok=True)
    mode = "dry-run" if args.dry_run else "run"
    label = "입력 확인" if args.dry_run else "성공"
    total_successes = total_errors = 0
    for repetition in range(1, args.repeat + 1):
        date = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d-%H%M%S")
        repeat_prefix = f"repeat-{repetition:02d}-" if args.repeat > 1 else ""
        output_dir = Path(mkdtemp(prefix=f"{mode}-{date}-{repeat_prefix}", dir=base))
        successes, errors = run(
            items, prompts, dictionary, ids, output_dir, client,
            decomposition_task_prompts=decomposition_task_prompts,
        )
        total_successes += successes
        total_errors += errors
        print(f"{label} {successes}건, 오류 {errors}건 — {output_dir}")
    if args.repeat > 1:
        print(f"전체 {label} {total_successes}건, 오류 {total_errors}건")
    return int(bool(total_errors))


if __name__ == "__main__":
    raise SystemExit(main())
