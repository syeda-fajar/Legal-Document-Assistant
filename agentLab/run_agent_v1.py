import argparse
import csv
import json
import time
from pathlib import Path
from llm import chat
from tools import TOOLS

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "testset.csv"
OUTPUT_CSV = BASE_DIR / "results_agent_v1.csv"
TRACES_FILE = BASE_DIR / "traces_v1.jsonl"
MAX_STEPS = 5

SYSTEM_PROMPT = """You are a legal and math assistant. You have 4 tools and must reply ONLY with valid JSON.

TOOLS:
1. search_docs: Search indexed legal documents for relevant passages.
   Format: {"tool": "search_docs", "args": {"query": "<search_terms>"}}
2. get_page: Read the full text of a specific page when a search snippet is incomplete.
   Format: {"tool": "get_page", "args": {"source_file": "<file.pdf>", "page": <page_number>}}
3. calculator: Evaluate arithmetic using numbers and + - * / ( ) only. Only use when the question asks for a calculation.
   Format: {"tool": "calculator", "args": {"expression": "<math_expression>"}}
4. date_add: Add a whole integer number of days to a date. Only use when the question asks to add days to a date.
   Format: {"tool": "date_add", "args": {"start_date": "YYYY-MM-DD", "days": <integer_days>}}

RULES:
- Questions about the contract or document content -> call search_docs first.
- Questions needing arithmetic or percentages -> call calculator using numbers from the question.
- Questions adding days to a date -> call date_add using a date and integer days from the question.
- Never copy placeholder tokens or invent numbers/dates not in the question or tool results.
- If search_docs finds no relevant answer in the document -> reply with NOT FOUND.
- When ready to give the final answer, include the cited files and pages (or [] if no document was used).

EXAMPLES:
Tool call:
{"tool": "search_docs", "args": {"query": "<search_terms>"}}

Final answer with document citation:
{"answer": "<concise_answer>", "sources": [{"file": "<file.pdf>", "page": "1"}]}

Final answer without document (math/date or not found):
{"answer": "NOT FOUND", "sources": []}"""


def parse_json_obj(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def is_correct(row: dict, answer: str) -> bool:
    a = answer.strip().lower()
    expected = row["expected_answer"].strip().lower()
    if row["type"] == "not_in_text":
        return "not found" in a
    return expected in a


def call_tool_safely(tool_name: str, args: dict, question: str) -> dict:
    fn = TOOLS[tool_name]
    if tool_name in {"calculator", "date_add"}:
        try:
            return fn(question=question, **args)
        except TypeError:
            return fn(**args)
    return fn(**args)


def run_agent_question(question: str) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps_trace = []
    broken_json_count = 0

    for step_num in range(1, MAX_STEPS + 1):
        raw = chat(messages, temperature=0)
        parsed = None

        for attempt in range(2):
            try:
                parsed = parse_json_obj(raw)
                break
            except Exception as exc:
                broken_json_count += 1
                if attempt == 0:
                    messages.append({"role": "assistant", "content": raw})
                    messages.append({
                        "role": "user",
                        "content": f"Invalid JSON ({exc}). Reply ONLY with valid JSON.",
                    })
                    raw = chat(messages, temperature=0)
                else:
                    return {
                        "answer": "ERROR_BROKEN_JSON",
                        "sources": [],
                        "steps": steps_trace,
                        "num_steps": step_num,
                        "broken_json": broken_json_count,
                    }

        if "answer" in parsed:
            return {
                "answer": str(parsed["answer"]).strip(),
                "sources": parsed.get("sources", []),
                "steps": steps_trace,
                "num_steps": step_num,
                "broken_json": broken_json_count,
            }

        tool_name = parsed.get("tool")
        args = parsed.get("args")

        if tool_name not in TOOLS:
            tool_result = {"error": f"Unknown tool '{tool_name}'. Allowed: {list(TOOLS.keys())}"}
        elif not isinstance(args, dict):
            tool_result = {"error": "'args' must be a JSON object."}
        else:
            try:
                tool_result = call_tool_safely(tool_name, args, question)
            except Exception as exc:
                tool_result = {"error": str(exc)}

        steps_trace.append({
            "step": step_num,
            "tool": tool_name,
            "args": args,
            "result": tool_result,
        })

        messages.append({"role": "assistant", "content": json.dumps(parsed)})
        messages.append({
            "role": "user",
            "content": f"Tool result: {json.dumps(tool_result)}",
        })

    return {
        "answer": "ERROR_MAX_STEPS",
        "sources": [],
        "steps": steps_trace,
        "num_steps": MAX_STEPS,
        "broken_json": broken_json_count,
    }


def load_done_ids(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    done = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("id"):
                done.add(str(r["id"]).strip())
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1, help="1-based start row in testset.csv")
    parser.add_argument("--end", type=int, default=999999, help="1-based end row in testset.csv")
    parser.add_argument("--reset", action="store_true", help="Delete existing output/trace files first")
    args = parser.parse_args()

    if args.reset:
        for p in (OUTPUT_CSV, TRACES_FILE):
            if p.exists():
                p.unlink()

    done_ids = load_done_ids(OUTPUT_CSV)
    fieldnames = [
        "id",
        "question",
        "expected_answer",
        "model_answer",
        "sources",
        "auto_correct",
        "num_steps",
        "broken_json",
        "type",
        "seconds",
    ]

    write_header = not OUTPUT_CSV.exists()
    new_rows = []

    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    selected = all_rows[max(args.start - 1, 0) : min(args.end, len(all_rows))]

    with OUTPUT_CSV.open("a", encoding="utf-8", newline="") as out_f, TRACES_FILE.open(
        "a", encoding="utf-8"
    ) as tf:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for row in selected:
            row_id = str(row["id"]).strip()
            if row_id in done_ids:
                continue

            status = (row.get("status") or "").strip().lower()
            if status == "skipped":
                rec = {
                    "id": row["id"],
                    "question": row["question"],
                    "expected_answer": row["expected_answer"],
                    "model_answer": "SKIPPED",
                    "sources": "",
                    "auto_correct": "",
                    "num_steps": 0,
                    "broken_json": 0,
                    "type": row["type"],
                    "seconds": 0.0,
                }
                writer.writerow(rec)
                new_rows.append(rec)
                continue

            start_t = time.perf_counter()
            outcome = run_agent_question(row["question"])
            elapsed = round(time.perf_counter() - start_t, 2)

            trace_record = {
                "id": row["id"],
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "steps": outcome["steps"],
                "num_steps": outcome["num_steps"],
                "broken_json": outcome["broken_json"],
                "final_answer": outcome["answer"],
                "sources": outcome["sources"],
            }
            tf.write(json.dumps(trace_record, ensure_ascii=False) + "\n")

            rec = {
                "id": row["id"],
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "model_answer": outcome["answer"],
                "sources": json.dumps(outcome["sources"], ensure_ascii=False),
                "auto_correct": is_correct(row, outcome["answer"]),
                "num_steps": outcome["num_steps"],
                "broken_json": outcome["broken_json"],
                "type": row["type"],
                "seconds": elapsed,
            }
            writer.writerow(rec)
            new_rows.append(rec)
            out_f.flush()
            tf.flush()

    print(f"Batch [{args.start}..{args.end}] wrote {len(new_rows)} new rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()