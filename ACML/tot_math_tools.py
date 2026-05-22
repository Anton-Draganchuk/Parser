from __future__ import annotations

import ast
import copy
import csv
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class QwenRunner:
    model_id: str
    tokenizer: Any
    model: Any
    device: str
    default_system: str = "You are a precise mathematical reasoning assistant."

    def __call__(
        self,
        prompt: str,
        system: str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
        n: int = 1,
    ) -> str | list[str]:
        import torch

        messages = [
            {"role": "system", "content": system or self.default_system},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        prompt_len = int(inputs.input_ids.shape[-1])
        do_sample = bool(temperature and temperature > 0)

        generation_config = copy.deepcopy(self.model.generation_config)
        generation_config.pad_token_id = self.tokenizer.eos_token_id
        generation_config.do_sample = do_sample
        if do_sample:
            generation_config.temperature = temperature
            generation_config.top_p = top_p
        else:
            # Qwen configs often include sampling defaults. Recent transformers
            # warns about them during greedy decoding, so clear them explicitly
            # for deterministic judge and final-answer calls.
            generation_config.temperature = None
            generation_config.top_p = None
            generation_config.top_k = None

        generation_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "generation_config": generation_config,
        }

        outputs = []
        with torch.inference_mode():
            for _ in range(n):
                generated = self.model.generate(**generation_kwargs)
                output_ids = generated[0][prompt_len:]
                response = self.tokenizer.decode(output_ids, skip_special_tokens=True)
                outputs.append(strip_thinking(response).strip())

        return outputs[0] if n == 1 else outputs


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def torch_dtype(dtype_name: str):
    import torch

    aliases = {
        "auto": "auto",
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if dtype_name not in aliases:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return aliases[dtype_name]


def load_qwen_runner(
    model_id: str,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    device_map: str | None = None,
    default_system: str = "You are a precise mathematical reasoning assistant.",
) -> QwenRunner:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {model_id}")
    print(f"torch={torch.__version__}, cuda_available={torch.cuda.is_available()}, device={device}")
    if torch.cuda.is_available():
        print(f"visible cuda devices={torch.cuda.device_count()}")
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            total_gb = props.total_memory / 1024**3
            print(f"  cuda:{idx}: {torch.cuda.get_device_name(idx)} ({total_gb:.1f} GB)")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs: dict[str, Any] = {"torch_dtype": torch_dtype(dtype)}
    if device_map:
        kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not device_map:
        model = model.to(device)
    model.eval()

    return QwenRunner(
        model_id=model_id,
        tokenizer=tokenizer,
        model=model,
        device=device,
        default_system=default_system,
    )


# ---------------------------------------------------------------------------
# Game of 24. This is intentionally close to the working Project.ipynb version.


def game24_query(runner: QwenRunner, prompt: str, max_new_tokens: int = 250) -> str:
    return runner(
        prompt,
        system="You are an expert at the Game of 24. Be precise and follow formatting rules strictly.",
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
    )


def generate_game24_thoughts(runner: QwenRunner, state: dict[str, Any], k: int = 15) -> list[dict[str, Any]]:
    numbers = state["numbers"]
    if len(numbers) <= 1:
        return []

    def fmt_num(x: float) -> str:
        return str(int(x)) if float(x).is_integer() else str(round(float(x), 6))

    num_str = ", ".join(fmt_num(x) for x in numbers)
    prompt = f"""Your current numbers are: [{num_str}].
Propose up to {k} different valid arithmetic operations (+, -, *, /) using exactly two numbers from the list.
Try to explore many diverse possibilities.

Output strictly in this format, one per line:
[num1] [op] [num2] = [result]

Example:
4 + 5 = 9
10 - 6 = 4

Reply ONLY with the formatted lines. Do not add any conversational text.
"""

    response = game24_query(runner, prompt)
    new_states = []

    def remove_num(items: list[float], val: float) -> bool:
        for i, x in enumerate(items):
            if abs(x - val) < 1e-4:
                items.pop(i)
                return True
        return False

    for line in response.splitlines():
        line = line.replace("`", "").strip()
        if not line:
            continue
        match = re.search(r"(-?[\d.]+)\s*([+\-*/])\s*(-?[\d.]+)", line)
        if not match:
            continue
        try:
            n1 = float(match.group(1))
            op = match.group(2)
            n2 = float(match.group(3))
            current = list(numbers)
            if not remove_num(current, n1):
                continue
            if not remove_num(current, n2):
                continue
            if op == "+":
                result = n1 + n2
            elif op == "-":
                result = n1 - n2
            elif op == "*":
                result = n1 * n2
            elif op == "/":
                if abs(n2) < 1e-8:
                    continue
                result = n1 / n2
            else:
                continue
            new_state = {
                "numbers": current + [result],
                "trajectory": state["trajectory"] + [f"{n1} {op} {n2} = {result}"],
            }
            if new_state not in new_states:
                new_states.append(new_state)
        except Exception:
            continue

    return new_states[:k]


def evaluate_game24_state(state: dict[str, Any]) -> float:
    numbers = state["numbers"]
    if len(numbers) == 1:
        return 10.0 if abs(numbers[0] - 24) < 1e-4 else 0.0
    score = 1.0
    if all(float(x).is_integer() and x > 0 for x in numbers):
        score += 1.0
    if any(abs(x - 24) < 1e-4 for x in numbers):
        score += 2.0
    return score


def is_game24_solution(state: dict[str, Any]) -> bool:
    return len(state["numbers"]) == 1 and abs(state["numbers"][0] - 24) < 1e-4


def bfs_game24_solve(runner: QwenRunner, numbers: list[int], beam_width: int = 25) -> dict[str, Any] | None:
    initial = {"numbers": [float(x) for x in numbers], "trajectory": []}
    current_states = [initial]

    for step in range(3):
        print(f"\nGame24 step {step + 1}: expanding {len(current_states)} states")
        next_states = []
        for state in current_states:
            for candidate in generate_game24_thoughts(runner, state, k=10):
                if candidate not in next_states:
                    next_states.append(candidate)
        if not next_states:
            return None
        evaluated = [(evaluate_game24_state(s), s) for s in next_states]
        evaluated.sort(key=lambda item: item[0], reverse=True)
        current_states = [state for _, state in evaluated[:beam_width]]
        for s in current_states[:5]:
            print(f"  {s['numbers']} | {s['trajectory']}")

    for state in current_states:
        if is_game24_solution(state):
            return state
    return None


# ---------------------------------------------------------------------------
# Math ToT.


@dataclass
class MathState:
    trajectory: list[str]
    score: float = 0.0
    evaluation: dict[str, Any] = field(default_factory=dict)


@dataclass
class MathSearchResult:
    problem: str
    best_state: MathState
    final_response: str
    final_answer: str | None
    history: list[list[MathState]]
    elapsed_sec: float
    final_candidates: list[dict[str, Any]] = field(default_factory=list)


def extract_json_object(text: str) -> dict[str, Any] | None:
    clean = text.strip()
    clean = re.sub(r"^```(?:json)?", "", clean).strip()
    clean = re.sub(r"```$", "", clean).strip()
    start = clean.find("{")
    end = clean.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    payload = clean[start : end + 1]
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(payload)
        except Exception:
            return None


def normalize_answer(text: Any) -> str | None:
    if text is None:
        return None
    value = str(text).strip()
    boxed = re.findall(r"\\boxed\s*\{([^{}]+)\}", value)
    if boxed:
        value = boxed[-1]
    answer_line = re.findall(r"(?:answer|final answer)\s*[:=]\s*\$?(-?\d+)", value, flags=re.IGNORECASE)
    if answer_line:
        return str(int(answer_line[-1]))
    numbers = re.findall(r"-?\d+", value.replace(",", ""))
    if numbers:
        return str(int(numbers[-1]))
    return None


def extract_final_answer(text: str) -> str | None:
    return normalize_answer(text)


def generate_math_next_steps(
    runner: QwenRunner,
    problem: str,
    trajectory: list[str],
    k: int = 4,
    max_new_tokens: int = 700,
) -> list[list[str]]:
    steps_text = "\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(trajectory))
    if not steps_text:
        steps_text = "No previous steps."

    prompt = f"""You are solving a competition math problem with Tree of Thoughts.

Problem:
{problem}

Current partial solution:
{steps_text}

Generate {k} different possible NEXT STEPS. Each next step must be:
- mathematically concrete;
- useful for getting closer to the final numeric answer;
- not a full solution unless the previous steps already justify it;
- different from the other proposed steps.

Output format exactly:
STEP:
<one proposed next step>
===
STEP:
<another proposed next step>
===
"""
    response = runner(
        prompt,
        system="You are an IMO-level mathematician generating candidate proof steps.",
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.95,
    )

    steps = []
    for block in str(response).split("==="):
        if "STEP:" not in block:
            continue
        step = block.split("STEP:", 1)[1].strip()
        step = re.sub(r"\n{3,}", "\n\n", step)
        if step:
            steps.append(step)

    if not steps:
        stripped = str(response).strip()
        if stripped:
            steps = [stripped]

    unique = []
    seen = set()
    for step in steps:
        key = re.sub(r"\s+", " ", step.lower())[:300]
        if key not in seen:
            seen.add(key)
            unique.append(step)

    return [trajectory + [step] for step in unique[:k]]


def evaluate_math_state(
    runner: QwenRunner,
    problem: str,
    trajectory: list[str],
    judge_repeats: int = 1,
    max_new_tokens: int = 700,
) -> tuple[float, dict[str, Any]]:
    if not trajectory:
        return 0.0, {"critique": "empty trajectory"}

    previous_steps = "\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(trajectory[:-1]))
    if not previous_steps:
        previous_steps = "No previous steps."
    candidate_step = trajectory[-1]
    full_steps = "\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(trajectory))

    prompt = f"""You are a strict olympiad math judge. Evaluate whether the LAST STEP is valid and whether it moves the solution closer to the final answer.

Problem:
{problem}

Previous accepted steps:
{previous_steps}

Candidate last step:
{candidate_step}

Full partial solution:
{full_steps}

Use this rubric:
- validity: 0 means false or unjustified, 10 means mathematically sound.
- progress: 0 means no useful progress, 10 means it substantially reduces the problem or nearly finishes it.
- relevance: 0 means off-topic, 10 means directly tied to the problem constraints.
- specificity: 0 means vague/repeated text, 10 means concrete equations, cases, bounds, constructions, or computations.
- risk: 0 means no obvious issue, 10 means likely dead-end, circular, or unsupported leap.

Penalize restating the problem, unsupported final answers, hidden assumptions, and steps that do not use the constraints.
Reward transformations that reduce variables, create useful invariants, split productive cases, derive checkable equations, or close a clear gap.

Return ONLY valid JSON:
{{
  "validity": 0,
  "progress": 0,
  "relevance": 0,
  "specificity": 0,
  "risk": 0,
  "is_complete": false,
  "final_answer": null,
  "fatal_error": false,
  "critique": "short reason",
  "next_gap": "most important remaining gap"
}}
"""

    evaluations = []
    scores = []
    for _ in range(max(1, judge_repeats)):
        response = runner(
            prompt,
            system="You are a skeptical math grader. Return machine-readable JSON only.",
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            top_p=0.9,
        )
        data = extract_json_object(str(response)) or {
            "validity": 3,
            "progress": 2,
            "relevance": 3,
            "specificity": 2,
            "risk": 7,
            "is_complete": False,
            "final_answer": None,
            "fatal_error": True,
            "critique": f"Could not parse judge JSON: {str(response)[:200]}",
            "next_gap": "Judge output parsing failed.",
        }
        for key in ["validity", "progress", "relevance", "specificity", "risk"]:
            try:
                data[key] = max(0.0, min(10.0, float(data.get(key, 0))))
            except Exception:
                data[key] = 0.0

        score = (
            0.35 * data["validity"]
            + 0.35 * data["progress"]
            + 0.15 * data["relevance"]
            + 0.15 * data["specificity"]
            - 0.30 * data["risk"]
        )
        if data.get("fatal_error"):
            score = min(score, 2.0)
        if data.get("is_complete") and normalize_answer(data.get("final_answer")) is not None:
            score = max(score, 8.5)
        score = max(0.0, min(10.0, score))
        data["score"] = score
        evaluations.append(data)
        scores.append(score)

    score = sum(scores) / len(scores)
    best_eval = max(evaluations, key=lambda item: item.get("score", 0))
    best_eval["judge_repeats"] = len(evaluations)
    best_eval["mean_score"] = score
    return score, best_eval


def synthesize_math_answer(
    runner: QwenRunner,
    problem: str,
    trajectory: list[str],
    max_new_tokens: int = 900,
) -> str:
    steps_text = "\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(trajectory))
    prompt = f"""Use the following Tree-of-Thoughts trajectory to write a concise final solution.
Do not ignore the trajectory. If a step is weak, repair it briefly.
The final line must be exactly:
ANSWER: <integer>

Problem:
{problem}

Trajectory:
{steps_text}
"""
    return str(
        runner(
            prompt,
            system="You are a precise competition math solver. End with ANSWER: <integer>.",
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
    )


def audit_math_answer(
    runner: QwenRunner,
    problem: str,
    trajectory: list[str],
    draft_response: str,
    max_new_tokens: int = 900,
) -> str:
    steps_text = "\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(trajectory))
    prompt = f"""You are auditing a proposed olympiad math solution.

Problem:
{problem}

Tree-of-Thoughts trajectory:
{steps_text}

Draft final solution:
{draft_response}

Check whether the final answer is actually justified. If the draft is wrong, repair the reasoning and give the corrected answer.
Do not preserve a wrong answer just because it appears in the draft.

Return ONLY valid JSON:
{{
  "is_valid": false,
  "critique": "short explanation of the main issue or why the solution is valid",
  "revised_solution": "concise corrected solution",
  "revised_answer": "final numeric answer"
}}
"""
    response = runner(
        prompt,
        system="You are a skeptical olympiad solution verifier. Return JSON only.",
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    data = extract_json_object(str(response))
    if not data:
        return draft_response

    revised_answer = normalize_answer(data.get("revised_answer"))
    revised_solution = str(data.get("revised_solution") or "").strip()
    critique = str(data.get("critique") or "").strip()

    if revised_answer and revised_solution:
        return f"{revised_solution}\n\nAudit: {critique}\n\nANSWER: {revised_answer}"
    if revised_answer:
        return f"{draft_response.rstrip()}\n\nAudit: {critique}\n\nANSWER: {revised_answer}"
    return draft_response


def verify_final_answer(
    runner: QwenRunner,
    problem: str,
    proposed_answer: str | None,
    proposed_solution: str,
    max_new_tokens: int = 700,
) -> dict[str, Any]:
    if proposed_answer is None:
        return {
            "verdict": "incorrect",
            "confidence": 0.0,
            "corrected_answer": None,
            "critique": "No numeric answer was extracted.",
        }

    prompt = f"""You are verifying an AIME/olympiad final numeric answer.

Problem:
{problem}

Proposed answer:
{proposed_answer}

Proposed solution:
{proposed_solution}

Check the proposed answer independently. Focus on whether the numeric answer follows from the problem, not on style.
If the proposed answer is wrong and you can identify the correct integer, set corrected_answer to that integer.

Return ONLY valid JSON:
{{
  "verdict": "correct",
  "confidence": 0,
  "corrected_answer": null,
  "critique": "short verification reason"
}}

Allowed verdict values: "correct", "incorrect", "uncertain".
Confidence is from 0 to 10.
"""
    response = runner(
        prompt,
        system="You are a skeptical numeric-answer verifier. Return JSON only.",
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    data = extract_json_object(str(response)) or {}
    verdict = str(data.get("verdict", "uncertain")).lower().strip()
    if verdict not in {"correct", "incorrect", "uncertain"}:
        verdict = "uncertain"
    try:
        confidence = max(0.0, min(10.0, float(data.get("confidence", 0))))
    except Exception:
        confidence = 0.0
    return {
        "verdict": verdict,
        "confidence": confidence,
        "corrected_answer": normalize_answer(data.get("corrected_answer")),
        "critique": str(data.get("critique", "")),
    }


def candidate_total_score(state_score: float, verification: dict[str, Any], answer: str | None) -> float:
    if answer is None:
        return -10.0
    verdict = verification.get("verdict")
    confidence = float(verification.get("confidence", 0.0))
    if verdict == "correct":
        verifier_score = confidence
    elif verdict == "uncertain":
        verifier_score = 0.45 * confidence
    else:
        verifier_score = -confidence
    return 0.35 * state_score + 0.65 * verifier_score


def final_candidate_states(best: MathState, history: list[list[MathState]], limit: int) -> list[MathState]:
    states = [best]
    if history:
        states.extend(history[-1])
    for layer in reversed(history[:-1]):
        states.extend(layer[:2])

    unique = []
    seen = set()
    for state in states:
        key = " || ".join(re.sub(r"\s+", " ", step.lower())[:260] for step in state.trajectory)
        if key in seen:
            continue
        seen.add(key)
        unique.append(state)
    unique.sort(key=lambda item: item.score, reverse=True)
    return unique[: max(1, limit)]


def build_final_candidates(
    runner: QwenRunner,
    problem: str,
    states: list[MathState],
) -> list[dict[str, Any]]:
    candidates = []
    for rank, state in enumerate(states, start=1):
        draft = synthesize_math_answer(runner, problem, state.trajectory)
        audited = audit_math_answer(runner, problem, state.trajectory, draft)
        answer = extract_final_answer(audited)
        verification = verify_final_answer(runner, problem, answer, audited)

        corrected_answer = verification.get("corrected_answer")
        if verification.get("verdict") == "incorrect" and corrected_answer is not None:
            answer_for_score = corrected_answer
            response_for_score = f"{audited.rstrip()}\n\nVerifier corrected answer: {corrected_answer}\nANSWER: {corrected_answer}"
        else:
            answer_for_score = answer
            response_for_score = audited

        total_score = candidate_total_score(state.score, verification, answer_for_score)
        candidates.append(
            {
                "rank": rank,
                "state_score": state.score,
                "trajectory": state.trajectory,
                "answer": answer_for_score,
                "raw_answer": answer,
                "response": response_for_score,
                "verification": verification,
                "total_score": total_score,
            }
        )

    candidates.sort(key=lambda item: item["total_score"], reverse=True)
    return candidates


def tot_math_solve(
    runner: QwenRunner,
    problem: str,
    max_depth: int = 5,
    beam_width: int = 4,
    branches_per_state: int = 4,
    pruning_threshold: float = 3.5,
    judge_repeats: int = 1,
    final_candidate_count: int = 3,
    verbose: bool = True,
) -> MathSearchResult:
    start = time.time()
    current = [MathState(trajectory=[], score=0.0, evaluation={})]
    history: list[list[MathState]] = []
    best = current[0]

    for depth in range(1, max_depth + 1):
        if verbose:
            print(f"\nToT depth {depth}: expanding {len(current)} states")
        candidates: list[MathState] = []
        seen = set()

        for state in current:
            next_trajectories = generate_math_next_steps(
                runner,
                problem,
                state.trajectory,
                k=branches_per_state,
            )
            for trajectory in next_trajectories:
                key = " || ".join(re.sub(r"\s+", " ", step.lower())[:260] for step in trajectory)
                if key in seen:
                    continue
                seen.add(key)
                score, evaluation = evaluate_math_state(
                    runner,
                    problem,
                    trajectory,
                    judge_repeats=judge_repeats,
                )
                if score >= pruning_threshold or evaluation.get("is_complete"):
                    candidates.append(MathState(trajectory=trajectory, score=score, evaluation=evaluation))

        if not candidates:
            if verbose:
                print("No candidates survived pruning.")
            break

        candidates.sort(key=lambda item: item.score, reverse=True)
        current = candidates[:beam_width]
        history.append(current)
        if current[0].score > best.score:
            best = current[0]

        if verbose:
            for rank, state in enumerate(current[: min(beam_width, 5)], start=1):
                critique = str(state.evaluation.get("critique", ""))[:160]
                print(f"  #{rank}: score={state.score:.2f}, complete={state.evaluation.get('is_complete')}, {critique}")

        complete = [state for state in current if state.evaluation.get("is_complete")]
        if complete:
            best = complete[0]
            if verbose:
                print("Evaluator marked a state as complete.")
            break

    candidate_states = final_candidate_states(best, history, final_candidate_count)
    final_candidates = build_final_candidates(runner, problem, candidate_states)
    chosen = final_candidates[0] if final_candidates else None
    final_response = chosen["response"] if chosen else ""
    final_answer = chosen["answer"] if chosen else None
    if chosen and verbose:
        verifier = chosen["verification"]
        print(
            "Final candidate selected: "
            f"answer={final_answer}, total_score={chosen['total_score']:.2f}, "
            f"verdict={verifier.get('verdict')}, confidence={verifier.get('confidence')}"
        )
    return MathSearchResult(
        problem=problem,
        best_state=best,
        final_response=final_response,
        final_answer=final_answer,
        history=history,
        elapsed_sec=time.time() - start,
        final_candidates=final_candidates,
    )


# ---------------------------------------------------------------------------
# Baseline and benchmark.


@dataclass
class BenchmarkItem:
    problem: str
    answer: str
    item_id: str = ""


@dataclass
class BenchmarkRecord:
    item_id: str
    problem: str
    gold: str
    baseline_answer: str | None
    baseline_correct: bool
    baseline_response: str
    baseline_time_sec: float
    tot_answer: str | None
    tot_correct: bool
    tot_response: str
    tot_score: float
    tot_steps: int
    tot_time_sec: float
    tot_final_candidates: list[dict[str, Any]] = field(default_factory=list)


def baseline_solve(
    runner: QwenRunner,
    problem: str,
    n_samples: int = 1,
    max_new_tokens: int = 900,
    temperature: float = 0.0,
) -> tuple[str | None, str]:
    prompt = f"""Solve the following AIME-style math problem.
Reason step by step, but keep the solution concise.
The final line must be exactly:
ANSWER: <integer>

Problem:
{problem}
"""
    responses = runner(
        prompt,
        system="You are a precise competition math solver. End with ANSWER: <integer>.",
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.95,
        n=n_samples,
    )
    if isinstance(responses, str):
        responses = [responses]
    answers = [extract_final_answer(response) for response in responses]
    answers = [answer for answer in answers if answer is not None]
    answer = Counter(answers).most_common(1)[0][0] if answers else None
    return answer, "\n\n--- SAMPLE ---\n\n".join(responses)


def is_correct(predicted: str | None, gold: str | None) -> bool:
    return predicted is not None and gold is not None and normalize_answer(predicted) == normalize_answer(gold)


def load_aime24(
    dataset_name: str = "math-ai/aime24",
    split: str = "test",
    limit: int | None = None,
    local_path: str | None = None,
) -> list[BenchmarkItem]:
    if local_path:
        rows = load_local_rows(local_path)
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Package 'datasets' is not available. Either install it on the server "
                "or pass local_path to a local JSON/JSONL/CSV copy of AIME24."
            ) from exc
        rows = list(load_dataset(dataset_name, split=split))

    items = [row_to_benchmark_item(row, index=i) for i, row in enumerate(rows)]
    items = [item for item in items if item.problem and item.answer]
    if limit is not None:
        items = items[:limit]
    return items


def load_local_rows(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text())
        return data if isinstance(data, list) else list(data.values())
    if p.suffix.lower() == ".csv":
        with p.open(newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported local dataset format: {path}")


def row_to_benchmark_item(row: dict[str, Any], index: int) -> BenchmarkItem:
    problem = first_present(
        row,
        ["problem", "Problem", "question", "Question", "raw_problem", "prompt", "content"],
    )
    if problem is None and "messages" in row:
        problem = extract_problem_from_messages(row["messages"])

    answer = first_present(
        row,
        ["answer", "Answer", "final_answer", "ground_truth", "target", "solution", "Solution"],
    )
    if isinstance(answer, dict):
        answer = first_present(answer, ["ground_truth", "answer", "value"])

    item_id = str(first_present(row, ["id", "ID", "problem_idx", "index"]) or index)
    return BenchmarkItem(problem=str(problem or ""), answer=normalize_answer(answer) or "", item_id=item_id)


def first_present(mapping: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


def extract_problem_from_messages(messages: Any) -> str:
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except Exception:
            return messages
    if not isinstance(messages, list):
        return ""
    user_messages = [m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    content = user_messages[-1] if user_messages else ""
    content = re.sub(r"(?is)solve the following math problem step by step\.?", "", content)
    content = re.sub(r"(?is)please put your final answer.*", "", content)
    content = re.sub(r"(?is)remember to put your final answer.*", "", content)
    return content.strip()


def run_aime_comparison(
    runner: QwenRunner,
    items: list[BenchmarkItem],
    limit: int | None = None,
    baseline_samples: int = 1,
    tot_max_depth: int = 4,
    tot_beam_width: int = 3,
    tot_branches_per_state: int = 3,
    tot_pruning_threshold: float = 3.5,
    judge_repeats: int = 1,
) -> list[BenchmarkRecord]:
    selected = items[:limit] if limit is not None else items
    records: list[BenchmarkRecord] = []

    for idx, item in enumerate(selected, start=1):
        gold = normalize_answer(item.answer)
        print("\n" + "=" * 90)
        print(f"[{idx}/{len(selected)}] id={item.item_id}, gold={gold}")
        print(item.problem[:700] + ("..." if len(item.problem) > 700 else ""))

        start = time.time()
        baseline_answer, baseline_response = baseline_solve(
            runner,
            item.problem,
            n_samples=baseline_samples,
            temperature=0.0 if baseline_samples == 1 else 0.7,
        )
        baseline_time = time.time() - start
        baseline_ok = is_correct(baseline_answer, gold)
        print(f"Baseline: answer={baseline_answer}, correct={baseline_ok}, time={baseline_time:.1f}s")

        tot_result = tot_math_solve(
            runner,
            item.problem,
            max_depth=tot_max_depth,
            beam_width=tot_beam_width,
            branches_per_state=tot_branches_per_state,
            pruning_threshold=tot_pruning_threshold,
            judge_repeats=judge_repeats,
            verbose=True,
        )
        tot_ok = is_correct(tot_result.final_answer, gold)
        print(f"ToT: answer={tot_result.final_answer}, correct={tot_ok}, time={tot_result.elapsed_sec:.1f}s")

        records.append(
            BenchmarkRecord(
                item_id=item.item_id,
                problem=item.problem,
                gold=gold or "",
                baseline_answer=baseline_answer,
                baseline_correct=baseline_ok,
                baseline_response=baseline_response,
                baseline_time_sec=baseline_time,
                tot_answer=tot_result.final_answer,
                tot_correct=tot_ok,
                tot_response=tot_result.final_response,
                tot_score=tot_result.best_state.score,
                tot_steps=len(tot_result.best_state.trajectory),
                tot_time_sec=tot_result.elapsed_sec,
                tot_final_candidates=tot_result.final_candidates,
            )
        )
        print_benchmark_summary(records)

    return records


def print_benchmark_summary(records: list[BenchmarkRecord]) -> None:
    if not records:
        print("No records.")
        return
    total = len(records)
    baseline_correct = sum(record.baseline_correct for record in records)
    tot_correct = sum(record.tot_correct for record in records)
    print("\nCurrent summary")
    print(f"Baseline accuracy: {baseline_correct / total:.3f} ({baseline_correct}/{total})")
    print(f"ToT accuracy:      {tot_correct / total:.3f} ({tot_correct}/{total})")
    print(f"Delta:             {(tot_correct - baseline_correct) / total:+.3f}")


def records_to_table(records: list[BenchmarkRecord]):
    rows = [record.__dict__ for record in records]
    try:
        import pandas as pd

        return pd.DataFrame(rows)
    except Exception:
        return rows


def save_records_csv(records: list[BenchmarkRecord], path: str) -> None:
    rows = [record.__dict__ for record in records]
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


DEMO_AIME_STYLE_SAMPLE = [
    BenchmarkItem(
        item_id="demo-1",
        problem="Find the sum of all positive integers n for which (n+3)/(n-3) is a positive integer.",
        answer="15",
    ),
    BenchmarkItem(
        item_id="demo-2",
        problem="Let x and y be real numbers such that x+y=4 and x^2+y^2=12. Find x^4+y^4.",
        answer="104",
    ),
    BenchmarkItem(
        item_id="demo-3",
        problem="A sequence is defined by a_1=1, a_2=2, and a_n=a_{n-1}+2a_{n-2} for n>=3. Find a_5.",
        answer="11",
    ),
]
