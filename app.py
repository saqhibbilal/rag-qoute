from utils import chunk_and_embed, answer_question
import os

def main():
    # Build or reload embeddings
    if not os.path.exists("embeddings"):
        print("Ingesting documents...")
        chunk_and_embed()
    else:
        print("Using existing knowledge base...")

    print("\n Type your question (Arabic or English). Type 'exit' to quit.\n")

    while True:
        query = input("❓> ").strip()
        if query.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        result = answer_question(query)
        print(f"\nAnswer: {result['answer']}")
        print(f"Sources: {', '.join(result['sources'])}")
        print(f"⚡ Latency: {result['latency_sec']} s | 💰 Cost: {result['cost_estimate']}\n")

if __name__ == "__main__":
    main()
