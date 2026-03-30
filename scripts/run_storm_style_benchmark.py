from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from wtb.sdk import WTBTestBench, WorkflowProject


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "med_qa_dataset" / "data_clean"
QUESTION_PATH = DATASET_ROOT / "questions" / "US" / "4_options" / "phrases_no_exclude_test.jsonl"
TEXTBOOK_DIR = DATASET_ROOT / "textbooks" / "en"
OUTPUT_DIR = ROOT / "benchmark_outputs" / "storm_style_medqa"
CACHE_PATH = OUTPUT_DIR / "corpus_cache.pkl"
TOKEN_RE = re.compile(r"[a-z0-9]+")


class QAState(TypedDict, total=False):
    question: str
    options: Dict[str, str]
    answer_idx: str
    answer: str
    meta_info: str
    metamap_phrases: List[str]
    planner_outline: List[Dict[str, Any]]
    evidence_packets: List[Dict[str, Any]]
    selected_contexts: List[Dict[str, Any]]
    predicted_idx: str
    predicted_answer: str
    confidence_margin: float
    correct: bool
    accuracy: float
    overall_score: float
    top_contexts: List[str]


@dataclass
class CorpusChunk:
    chunk_id: str
    source: str
    text: str
    token_counts: Counter
    norm: float


@dataclass
class CorpusIndex:
    chunks: List[CorpusChunk]
    idf: Dict[str, float]


_CORPUS_INDEX: CorpusIndex | None = None


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def tfidf_counts(tokens: List[str], idf: Dict[str, float]) -> Counter:
    counts = Counter(tokens)
    return Counter({token: count * idf.get(token, 1.0) for token, count in counts.items()})


def cosine_similarity(left: Counter, right: Counter, right_norm: float) -> float:
    if not left or not right:
        return 0.0
    left_norm = math.sqrt(sum(v * v for v in left.values())) or 1.0
    dot = 0.0
    for token, value in left.items():
        dot += value * right.get(token, 0.0)
    return dot / (left_norm * right_norm)


def build_corpus_index(force_rebuild: bool = False) -> CorpusIndex:
    if not force_rebuild and CACHE_PATH.exists():
        with CACHE_PATH.open("rb") as fh:
            return pickle.load(fh)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    chunks: List[CorpusChunk] = []
    docs = sorted(TEXTBOOK_DIR.glob("*.txt"))
    for doc in docs:
        text = doc.read_text(encoding="utf-8", errors="ignore")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunk_index = 0
        for paragraph in paragraphs:
            tokens = tokenize(paragraph)
            if len(tokens) < 20:
                continue
            window = 140
            stride = 110
            for start in range(0, len(tokens), stride):
                token_slice = tokens[start:start + window]
                if len(token_slice) < 20:
                    continue
                chunk_text = " ".join(token_slice)
                counts = Counter(token_slice)
                norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
                chunks.append(
                    CorpusChunk(
                        chunk_id=f"{doc.stem}:{chunk_index}",
                        source=doc.name,
                        text=chunk_text,
                        token_counts=counts,
                        norm=norm,
                    )
                )
                chunk_index += 1
                if start + window >= len(tokens):
                    break

    df = Counter()
    for chunk in chunks:
        df.update(chunk.token_counts.keys())

    total_docs = max(len(chunks), 1)
    idf = {
        token: math.log((1 + total_docs) / (1 + freq)) + 1.0
        for token, freq in df.items()
    }

    index = CorpusIndex(chunks=chunks, idf=idf)
    with CACHE_PATH.open("wb") as fh:
        pickle.dump(index, fh)
    return index


def get_corpus_index() -> CorpusIndex:
    global _CORPUS_INDEX
    if _CORPUS_INDEX is None:
        _CORPUS_INDEX = build_corpus_index()
    return _CORPUS_INDEX


def create_graph():
    graph = StateGraph(QAState)
    graph.add_node("planner_agent", planner_agent)
    graph.add_node("parallel_evidence_agents", parallel_evidence_agents)
    graph.add_node("moderator_agent", moderator_agent)
    graph.add_node("evaluate_prediction", evaluate_prediction)
    graph.set_entry_point("planner_agent")
    graph.add_edge("planner_agent", "parallel_evidence_agents")
    graph.add_edge("parallel_evidence_agents", "moderator_agent")
    graph.add_edge("moderator_agent", "evaluate_prediction")
    graph.add_edge("evaluate_prediction", END)
    return graph


def planner_agent(state: QAState) -> Dict[str, Any]:
    variant = state.get("_variant_config", {})
    strategy = variant.get("strategy", "storm_hierarchical")
    question_tokens = tokenize(state["question"])
    outline: List[Dict[str, Any]] = [
        {
            "role": "topic_outline",
            "tokens": question_tokens,
            "weight": 1.0,
        }
    ]

    if strategy in {"storm_hierarchical", "storm_hybrid"}:
        for phrase in state.get("metamap_phrases", [])[:6]:
            phrase_tokens = tokenize(phrase)
            if len(phrase_tokens) >= 2:
                outline.append(
                    {
                        "role": "supporting_fact",
                        "tokens": phrase_tokens,
                        "weight": 0.8,
                    }
                )

    if strategy in {"storm_option_panel", "storm_hybrid"}:
        for key, option_text in state["options"].items():
            outline.append(
                {
                    "role": f"candidate_{key}",
                    "option": key,
                    "tokens": question_tokens + tokenize(option_text),
                    "weight": 0.9,
                }
            )

    return {"planner_outline": outline}


def gather_top_chunks(tokens: List[str], weight: float, top_k: int) -> List[Dict[str, Any]]:
    index = get_corpus_index()
    query_vector = tfidf_counts(tokens, index.idf)
    scored: List[tuple[float, CorpusChunk]] = []
    for chunk in index.chunks:
        score = cosine_similarity(query_vector, chunk.token_counts, chunk.norm)
        if score > 0:
            scored.append((score * weight, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "chunk_id": chunk.chunk_id,
            "source": chunk.source,
            "text": chunk.text,
            "score": score,
        }
        for score, chunk in scored[:top_k]
    ]


def parallel_evidence_agents(state: QAState) -> Dict[str, Any]:
    variant = state.get("_variant_config", {})
    top_k = int(variant.get("top_k", 3))
    packets: List[Dict[str, Any]] = []
    merged_contexts: List[Dict[str, Any]] = []

    for item in state.get("planner_outline", []):
        gathered = gather_top_chunks(item["tokens"], item["weight"], top_k)
        packets.append(
            {
                "role": item["role"],
                "option": item.get("option"),
                "contexts": gathered,
            }
        )
        merged_contexts.extend(gathered)

    merged_contexts.sort(key=lambda entry: entry["score"], reverse=True)
    unique_contexts: List[Dict[str, Any]] = []
    seen = set()
    for entry in merged_contexts:
        if entry["chunk_id"] in seen:
            continue
        seen.add(entry["chunk_id"])
        unique_contexts.append(entry)

    return {
        "evidence_packets": packets,
        "top_contexts": [entry["text"] for entry in unique_contexts[:3]],
    }


def moderator_agent(state: QAState) -> Dict[str, Any]:
    index = get_corpus_index()
    variant = state.get("_variant_config", {})
    strategy = variant.get("strategy", "storm_hierarchical")
    packets = state.get("evidence_packets", [])

    if not packets:
        first_key = sorted(state["options"].keys())[0]
        return {
            "selected_contexts": [],
            "predicted_idx": first_key,
            "predicted_answer": state["options"][first_key],
            "confidence_margin": 0.0,
        }

    selected_contexts: List[Dict[str, Any]] = []
    context_signal = Counter()
    option_signal = Counter()
    question_tokens = tokenize(state["question"])

    for packet in packets:
        for ctx in packet["contexts"]:
            selected_contexts.append(ctx)
            for token in tokenize(ctx["text"]):
                context_signal[token] += ctx["score"]
            if packet.get("option"):
                option_signal[packet["option"]] += ctx["score"]

    option_rankings: List[tuple[float, str, str]] = []
    for key, option_text in state["options"].items():
        option_tokens = tokenize(option_text)
        option_vector = tfidf_counts(question_tokens + option_tokens, index.idf)
        lexical_score = sum(context_signal.get(token, 0.0) for token in option_tokens)
        semantic_score = 0.0
        for ctx in selected_contexts:
            ctx_counts = Counter(tokenize(ctx["text"]))
            ctx_norm = math.sqrt(sum(v * v for v in ctx_counts.values())) or 1.0
            semantic_score = max(semantic_score, cosine_similarity(option_vector, ctx_counts, ctx_norm))

        if strategy == "storm_hierarchical":
            final_score = lexical_score + 0.30 * semantic_score + 0.20 * option_signal.get(key, 0.0)
        elif strategy == "storm_option_panel":
            final_score = 0.60 * lexical_score + 0.35 * semantic_score + 0.35 * option_signal.get(key, 0.0)
        else:
            final_score = 0.75 * lexical_score + 0.40 * semantic_score + 0.25 * option_signal.get(key, 0.0)

        option_rankings.append((final_score, key, option_text))

    option_rankings.sort(key=lambda item: item[0], reverse=True)
    best = option_rankings[0]
    runner_up = option_rankings[1][0] if len(option_rankings) > 1 else 0.0

    selected_contexts.sort(key=lambda entry: entry["score"], reverse=True)
    return {
        "selected_contexts": selected_contexts[:4],
        "predicted_idx": best[1],
        "predicted_answer": best[2],
        "confidence_margin": best[0] - runner_up,
    }


def evaluate_prediction(state: QAState) -> Dict[str, Any]:
    correct = state.get("predicted_idx") == state.get("answer_idx")
    score = 1.0 if correct else 0.0
    return {
        "correct": correct,
        "accuracy": score,
        "overall_score": score,
    }


def load_questions(sample_size: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with QUESTION_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            rows.append(row)
            if len(rows) >= sample_size:
                break
    return rows


def run_benchmark(sample_size: int, force_rebuild: bool = False) -> Dict[str, Any]:
    if force_rebuild and CACHE_PATH.exists():
        CACHE_PATH.unlink()

    start_time = time.time()
    corpus = get_corpus_index()
    questions = load_questions(sample_size)

    bench = WTBTestBench.create(mode="development", data_dir=str(OUTPUT_DIR / "wtb_data"))
    project = WorkflowProject(
        name=f"storm_style_benchmark_{int(time.time())}",
        graph_factory=create_graph,
        description="STORM-style hierarchical planner + panel + moderator benchmark on MedQA",
    )
    bench.register_project(project)

    variants = [
        {"name": "storm_hierarchical", "config": {"strategy": "storm_hierarchical", "top_k": 3}},
        {"name": "storm_option_panel", "config": {"strategy": "storm_option_panel", "top_k": 3}},
        {"name": "storm_hybrid", "config": {"strategy": "storm_hybrid", "top_k": 4}},
    ]

    results: Dict[str, Any] = {
        "sample_size": sample_size,
        "corpus_chunks": len(corpus.chunks),
        "textbook_files": len(list(TEXTBOOK_DIR.glob("*.txt"))),
        "variants": {},
        "duration_seconds": 0.0,
        "implementation_note": (
            "This is a WTB-native STORM-style adaptation based on a hierarchical planner, "
            "parallel evidence gathering, and moderator synthesis pattern."
        ),
    }

    for variant in variants:
        name = variant["name"]
        variant_failures: List[Dict[str, Any]] = []
        correct = 0

        for idx, row in enumerate(questions):
            execution = bench.run(
                project=project.name,
                initial_state=row,
                variant_config=variant["config"],
            )
            final_state = bench.get_state(execution.id).workflow_variables
            is_correct = bool(final_state.get("correct"))
            correct += int(is_correct)

            if not is_correct:
                variant_failures.append(
                    {
                        "question_number": idx + 1,
                        "question": row["question"],
                        "gold_idx": row["answer_idx"],
                        "gold_answer": row["answer"],
                        "predicted_idx": final_state.get("predicted_idx"),
                        "predicted_answer": final_state.get("predicted_answer"),
                        "confidence_margin": final_state.get("confidence_margin"),
                        "meta_info": row.get("meta_info"),
                        "top_contexts": final_state.get("top_contexts", []),
                        "selected_contexts": final_state.get("selected_contexts", []),
                        "options": row["options"],
                    }
                )

        accuracy = correct / len(questions) if questions else 0.0
        results["variants"][name] = {
            "accuracy": accuracy,
            "correct": correct,
            "incorrect": len(questions) - correct,
            "failures": variant_failures,
        }

    results["duration_seconds"] = time.time() - start_time
    return results


def write_reports(results: Dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# STORM Style MedQA Benchmark",
        "",
        results["implementation_note"],
        "",
        f"- Sample size: {results['sample_size']}",
        f"- Textbook files: {results['textbook_files']}",
        f"- Corpus chunks: {results['corpus_chunks']}",
        f"- Duration (s): {results['duration_seconds']:.2f}",
        "",
        "## Variant Results",
        "",
    ]

    for name, info in results["variants"].items():
        lines.append(f"### {name}")
        lines.append(f"- Accuracy: {info['accuracy']:.3f} ({info['correct']}/{results['sample_size']})")
        lines.append(f"- Failure count: {info['incorrect']}")
        lines.append("")
        lines.append("#### Example Failure Cases")
        lines.append("")
        for failure in info["failures"][:5]:
            lines.append(f"- Q{failure['question_number']}: predicted `{failure['predicted_idx']}` but gold was `{failure['gold_idx']}`")
            lines.append(f"  Question: {failure['question']}")
            lines.append(f"  Gold: {failure['gold_answer']}")
            lines.append(f"  Predicted: {failure['predicted_answer']}")
        lines.append("")

        failure_path = OUTPUT_DIR / f"failures_{name}.json"
        failure_path.write_text(json.dumps(info["failures"], indent=2), encoding="utf-8")

    (OUTPUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a STORM-style MedQA benchmark with WTB.")
    parser.add_argument("--sample-size", type=int, default=20, help="Number of test examples to run.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild the textbook corpus cache.")
    args = parser.parse_args()

    results = run_benchmark(sample_size=args.sample_size, force_rebuild=args.force_rebuild)
    write_reports(results)

    print(json.dumps({
        "sample_size": results["sample_size"],
        "duration_seconds": round(results["duration_seconds"], 2),
        "variants": {
            name: {
                "accuracy": round(info["accuracy"], 4),
                "incorrect": info["incorrect"],
            }
            for name, info in results["variants"].items()
        },
        "output_dir": str(OUTPUT_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
