from .embeddings import VectorStore


class RAGEngine:
    def __init__(self, vector_store: VectorStore, ollama_model: str = "llama3"):
        self.store = vector_store
        self.ollama_model = ollama_model

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        return self.store.search(query, k=k)

    def generate(self, query: str, k: int = 5) -> tuple[str, list[dict]]:
        context = self.retrieve(query, k=k)
        if not context:
            return "No relevant evidence found.", []
        prompt_parts = []
        for i, item in enumerate(context, 1):
            prompt_parts.append(f"[Source {i}] {item.get('title','')}\nSource: {item.get('source','')}\nContent: {item.get('content','')[:1500]}")
        prompt = f'''You are a current-affairs research assistant.
Answer the user's question only from the supplied evidence.
If the evidence is insufficient, say so.
Cite evidence as [Source N].

Question:
{query}

Evidence:
{chr(10).join(prompt_parts)}
'''
        try:
            import ollama
            response = ollama.chat(model=self.ollama_model, messages=[{"role": "user", "content": prompt}])
            answer = response["message"]["content"]
        except Exception as exc:
            answer = f"Llama 3 is unavailable. Retrieved evidence is shown below. To enable generation, run `ollama pull {self.ollama_model}`. (Technical detail: {exc})"
        return answer, context
