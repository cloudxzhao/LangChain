"""本地 BERT embedding（无需联网下载）"""
from langchain_core.embeddings import Embeddings
from transformers import AutoTokenizer, AutoModel
import torch


class LocalBertEmbeddings(Embeddings):
    """使用本地缓存的 bert-base-chinese 生成 embedding 向量"""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-chinese")
        self.model = AutoModel.from_pretrained("google-bert/bert-base-chinese")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze().tolist()
