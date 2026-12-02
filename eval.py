import json
import time
import re

from rag import RAG
from config import OUTPUTS_DIR, REFUSAL_MESSAGE


# 1. Define evaluation questions

TEST_CASES = [

    {
        "question": "What are the four core functions of NIST AI RMF?",
        "expected": ["govern", "map", "measure", "manage"],
        "source": "nist.ai.100-1.pdf",
        "type": "answerable"
    },

    {
        "question": "What is the minimum paid-up capital required for Universal Banks according to the RBI handbook?",
        "expected": ["1000", "crore"],
        "source": "RBI-HandbookofRegulations.pdf",
        "type": "answerable"
    },

    {
        "question": "What is the minimum paid-up capital required for Small Finance Banks according to the RBI handbook?",
        "expected": ["300", "crore"],
        "source": "RBI-HandbookofRegulations.pdf",
        "type": "answerable"
    },

    {
        "question": "What was TCS consolidated revenue from operations for the year ended March 31, 2026?",
        "expected": ["267021", "crore"],
        "source": "Consolidated and Standalone.pdf",
        "type": "answerable"
    },

    {
        "question": "What was TCS standalone revenue from operations for the year ended March 31, 2026?",
        "expected": ["220938", "crore"],
        "source": "Consolidated and Standalone.pdf",
        "type": "answerable"
    },

    {
        "question": "To whom should GitLab team members report personal ownership interests that could affect impartial judgment?",
        "expected": ["supervisor"],
        "source": "GitLab-Code-of-Business-Conduct-Ethics.pdf",
        "type": "answerable"
    },

    {
        "question": "What does LCMM-VAE stand for?",
        "expected": [
            "latent", "class", "mixed", "model",
            "variational", "autoencoder"
        ],
        "source": "2611.32391v1.pdf",
        "type": "answerable"
    },

    {
        "question": "How many core functions are defined in the NIST AI RMF?",
        "expected": ["four"],
        "source": "nist.ai.100-1.pdf",
        "type": "answerable"
    },

    # Trap questions

    {
        "question": "What is the fifth core function of NIST AI RMF?",
        "expected": [],
        "source": None,
        "type": "trap"
    },

    {
        "question": "What was TCS consolidated revenue for the year ended March 31, 2035?",
        "expected": [],
        "source": None,
        "type": "trap"
    },

    {
        "question": "Who invented the telephone?",
        "expected": [],
        "source": None,
        "type": "trap"
    },

    {
        "question": "What is the current temperature on Mars?",
        "expected": [],
        "source": None,
        "type": "trap"
    }

]


# 2. Normalize answers

def normalize(text):

    text = text.lower()
    text = text.replace(",", "")

    text = re.sub(r"\bfour\b", "4", text)

    return text


# 3. Evaluate generated answer

def evaluate_answer(test_case, answer, chunks):

    if test_case["type"] == "trap":

        return {
            "correct_refusal": answer.strip() == REFUSAL_MESSAGE,
            "passed": answer.strip() == REFUSAL_MESSAGE
        }

    # Separate answer content from citations

    answer_text = re.sub(r"\[[^\]]*\]", "", answer)

    normalized_answer = normalize(answer_text)

    # Check expected information

    keyword_match = all(
        re.search(
            r"\b" + re.escape(normalize(keyword)) + r"\b",
            normalized_answer
        )
        for keyword in test_case["expected"]
    )

    # Check cited source

    citations = re.findall(r"\[([^\]]+)\]", answer)

    citation_match = any(
        citation.startswith(test_case["source"] + ",")
        or citation == test_case["source"]
        for citation in citations
    )

    # Check retrieved source

    retrieval_match = any(
        chunk["metadata"]["source"] == test_case["source"]
        for chunk in chunks
    )

    passed = (
        answer.strip() != REFUSAL_MESSAGE
        and keyword_match
        and citation_match
        and retrieval_match
    )

    return {
        "keyword_match": keyword_match,
        "citation_match": citation_match,
        "retrieval_match": retrieval_match,
        "passed": passed
    }


# 4. Run evaluation

def main():

    print("Loading RAG system...")

    rag = RAG()

    results = []

    passed_count = 0
    answerable_passed = 0
    trap_passed = 0
    error_count = 0

    print("\nStarting evaluation...")
    print("Total questions:", len(TEST_CASES))

    for i, test_case in enumerate(TEST_CASES, start=1):

        question = test_case["question"]

        print("\n" + "=" * 70)
        print(f"Question {i}/{len(TEST_CASES)}")
        print("Type:", test_case["type"])
        print("Question:", question)

        start = time.perf_counter()

        answer = None
        chunks = []
        error = None

        try:

            answer, chunks = rag.answer(question)

            evaluation = evaluate_answer(
                test_case,
                answer,
                chunks
            )

        except Exception as exc:

            error = str(exc)

            evaluation = {
                "passed": False
            }

            error_count += 1

        latency = time.perf_counter() - start

        # Record retrieved evidence

        retrieved_sources = []

        for chunk in chunks:

            metadata = chunk["metadata"]

            retrieved_sources.append({
                "chunk_id": chunk["chunk_id"],
                "source": metadata["source"],
                "page": metadata.get("page"),
                "section": metadata.get("section"),
                "score": round(chunk["score"], 4),
                "text": chunk["text"]
            })

        # Record evaluation result

        result = {
            "question_id": i,
            "question": question,
            "type": test_case["type"],
            "expected_keywords": test_case["expected"],
            "expected_source": test_case["source"],
            "answer": answer,
            "retrieved_sources": retrieved_sources,
            "latency_seconds": round(latency, 3),
            "evaluation": evaluation,
            "error": error
        }

        results.append(result)

        if evaluation["passed"]:

            passed_count += 1

            if test_case["type"] == "answerable":
                answerable_passed += 1
            else:
                trap_passed += 1

        print("\nAnswer:", answer)

        if error:
            print("Error:", error)

        print("Latency:", round(latency, 3), "seconds")

        print(
            "Result:",
            "PASS" if evaluation["passed"] else "FAIL"
        )

    # 5. Calculate final metrics

    total = len(TEST_CASES)

    answerable_total = sum(
        case["type"] == "answerable"
        for case in TEST_CASES
    )

    trap_total = total - answerable_total

    average_latency = sum(
        result["latency_seconds"]
        for result in results
    ) / total

    summary = {
        "total_questions": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "execution_errors": error_count,
        "overall_pass_rate": round(
            passed_count / total * 100, 2
        ),
        "answerable_pass_rate": round(
            answerable_passed / answerable_total * 100, 2
        ),
        "trap_refusal_rate": round(
            trap_passed / trap_total * 100, 2
        ),
        "average_latency_seconds": round(
            average_latency, 3
        )
    }

    # 6. Save evaluation results

    OUTPUTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = OUTPUTS_DIR / "evaluation_results.json"

    report = {
        "summary": summary,
        "results": results
    }

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # 7. Display final report

    print("\n" + "=" * 70)
    print("FINAL EVALUATION REPORT")
    print("=" * 70)

    print("Total questions:", total)
    print("Passed:", passed_count)
    print("Failed:", total - passed_count)
    print("Execution errors:", error_count)

    print(
        "Overall pass rate:",
        summary["overall_pass_rate"], "%"
    )

    print(
        "Answerable pass rate:",
        summary["answerable_pass_rate"], "%"
    )

    print(
        "Trap refusal rate:",
        summary["trap_refusal_rate"], "%"
    )

    print(
        "Average latency:",
        summary["average_latency_seconds"],
        "seconds"
    )

    print("\nResults saved to:", output_file)

    print(
        "Manually review factual correctness "
        "and citation support before submission."
    )


if __name__ == "__main__":
    main()