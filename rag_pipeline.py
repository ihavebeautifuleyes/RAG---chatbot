import config

import json
import faiss
import requests
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from collections import deque

from sentence_transformers import SentenceTransformer


class FAISSRetriever:

    def __init__(self):
        store = Path(config.INDEX_DIR)
        self.index = faiss.read_index(str(store / "index.faiss"))

        with open(store / "documents.json", "r", encoding="utf-8") as f:
            self.documents = json.load(f)

        self.embed_model = SentenceTransformer(
            config.EMBED_MODEL_NAME, local_files_only=True
        )

    def search(self, query: str, top_k: int = 3) -> list:
        query_vec = self.embed_model.encode(
            [query], normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc = self.documents[idx]
            doc["relevance_score"] = round(float(score), 4)
            results.append(doc)

        return results


class SessionMemory:

    def __init__(self, max_turns=3):
        self.history = deque(maxlen=max_turns)

    def add(self, question, answer):
        self.history.append({"q": question, "a": answer[:200]})

    def get_context(self):
        if not self.history:
            return ""
        lines = []
        for turn in self.history:
            lines.append(f"User: {turn['q']}")
            lines.append(f"Assistant: {turn['a']}")
        return "\n".join(lines)

    def reset(self):
        self.history.clear()


class RAGPipeline:

    def __init__(self):
        self.retriever = FAISSRetriever()

        with open(Path(config.INDEX_DIR) / "metadata.json", "r") as f:
            self.metadata = json.load(f)

        self.sessions: Dict[str, SessionMemory] = {}

    def _get_session(self, session_id: str) -> SessionMemory:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionMemory(max_turns=3)
        return self.sessions[session_id]

    def _call_ollama(self, prompt: str, num_predict: int = 300) -> str:
        response = requests.post(
            f"{config.OLLAMA_URL}/api/generate",
            json={
                "model": config.LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": num_predict,
                    "temperature": 0.1,
                }
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["response"]

    def _condense_question(self, question: str, memory: SessionMemory) -> str:
        if not memory.history:
            return question

        chat_history = memory.get_context()

        condense_prompt = f"""Given the chat history and a follow-up question, rewrite the follow-up question to be a standalone question that captures all necessary context. Output ONLY the rewritten question, nothing else.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""

        try:
            response = requests.post(
                f"{config.OLLAMA_URL}/api/generate",
                json={
                    "model": config.LLM_MODEL,
                    "prompt": condense_prompt,
                    "stream": False,
                    "options": {
                        "num_predict": 80,
                        "temperature": 0.0,
                    }
                },
                timeout=30,
            )
            response.raise_for_status()
            standalone = response.json()["response"].strip()
            standalone = standalone.strip('"').strip("'").split("\n")[0]
            return standalone if standalone else question
        except Exception:
            return question

    def ask(self, question: str, session_id: str = "default") -> Dict[str, Any]:
        memory = self._get_session(session_id)

        standalone_question = self._condense_question(question, memory)

        results = self.retriever.search(standalone_question, top_k=config.TOP_K)

        context = "\n\n---\n\n".join([r["full_text"] for r in results])
        chat_history = memory.get_context()

        prompt = f"""You are an expert Python assistant. Answer using ONLY the context below.
Include code examples when relevant. Be concise.

{f"Chat History:{chr(10)}{chat_history}{chr(10)}" if chat_history else ""}
Context:
{context}

Question: {question}

Answer:"""

        answer = self._call_ollama(prompt)
        memory.add(question, answer)

        sources = []
        seen = set()
        for r in results:
            title = r.get("title", "Unknown")
            if title not in seen:
                sources.append({
                    "title": title,
                    "tags": r.get("tags", ""),
                    "answer_score": r.get("a_score", 0),
                    "relevance_score": r.get("relevance_score", 0),
                })
                seen.add(title)

        return {
            "answer": answer,
            "sources": sources,
            "session_id": session_id,
            "standalone_question": standalone_question,
        }

    def reset_session(self, session_id: str = "default"):
        if session_id in self.sessions:
            del self.sessions[session_id]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": self.metadata.get("total_documents", 0),
            "embedding_model": self.metadata.get("embedding_model", ""),
            "llm_model": config.LLM_MODEL,
            "active_sessions": len(self.sessions),
        }