import sys
import time
import requests

from flask import Flask, render_template, request, jsonify
from rag import RAG

app = Flask(__name__)

print("Loading RAG system...")
rag = RAG()


# Web interface
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    start = time.perf_counter()

    try:
        answer, chunks = rag.answer(question)

        return jsonify({
            "answer": answer,
            "latency": time.perf_counter() - start
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500


# Terminal interface
def main():
    print("\nDocument Question Answering System")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        start = time.perf_counter()

        try:
            answer, chunks = rag.answer(question)
            print("\nAnswer:")
            print(answer)

        except (requests.exceptions.RequestException, ValueError) as error:
            print("Error:", error)

        finally:
            latency = time.perf_counter() - start
            print(f"\nLatency: {latency:.3f} seconds")


if __name__ == "__main__":
    if "--web" in sys.argv:
        app.run(host="127.0.0.1", port=5000, debug=False)
    else:
        main()