#!/usr/bin/env python3
"""
RAG 核心概念演示
从零实现：文档切分 → 向量化 → 检索 → 生成

依赖安装：
pip install langchain langchain-openai chromadb tiktoken bs4

环境变量：
export OPENAI_API_KEY=sk-xxxxx
"""

import os
import math
from typing import List, Dict, Tuple

# ─────────────────────────────────────────────────────────────
# 第一部分：模拟文档和切分（Chunking）
# ─────────────────────────────────────────────────────────────

class Document:
    """模拟一个文档/段落"""
    def __init__(self, content: str, metadata: Dict = None):
        self.page_content = content
        self.metadata = metadata or {}

class SimpleTextSplitter:
    """
    简单文本切分器 - 固定字数切分，可设置重叠
    这是最基础的切分方式，实际项目用 RecursiveCharacterTextSplitter
    """
    def __init__(self, chunk_size: int = 100, chunk_overlap: int = 20):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap  # 下次从头重叠处开始

        return chunks

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """切分文档列表"""
        chunks = []
        for doc in documents:
            texts = self.split_text(doc.page_content)
            for i, text in enumerate(texts):
                chunks.append(Document(
                    content=text,
                    metadata={**doc.metadata, "chunk_index": i}
                ))
        return chunks

# 演示
sample_doc = Document(
    content="""
    金融科技是指利用人工智能、区块链、云计算、大数据等技术手段，
    提升金融服务的效率、透明度和可及性的新兴领域。近年来，
    随着人工智能技术的快速发展，AI在金融领域的应用越来越广泛，
    包括智能风控、智能投研、智能客服、合规审查等多个方面。

    根据2024年中国金融科技发展报告，银行业金融科技投入同比增长23%，
    保险业同比增长35%，证券业同比增长41%。预计到2025年，
    中国金融科技市场规模将达到3万亿元。

    在AI应用层面，大语言模型(LLM)在金融领域的落地主要体现在以下几个方面：
    一是智能投研助手，可以自动分析海量研报和公告，生成投资建议；
    二是智能风控系统，可以实时监控交易异常，识别欺诈行为；
    三是智能客服，可以7×24小时为客户提供个性化服务；
    四是合规审查自动化，可以自动检查业务操作的合规性。
    """,
    metadata={"source": "金融科技发展报告", "year": 2024}
)

splitter = SimpleTextSplitter(chunk_size=80, chunk_overlap=15)
chunks = splitter.split_text(sample_doc.page_content)

print("=" * 60)
print("Step 1: 文档切分（Chunking）")
print("=" * 60)
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {chunk}")
    print()

# ─────────────────────────────────────────────────────────────
# 第二部分：简化 Embedding（数学原理演示）
# ─────────────────────────────────────────────────────────────

class NaiveEmbedding:
    """
    简化版 Embedding 演示 - 用词频向量代替真实语义向量
    真实场景用 OpenAI / BGE / M3E 等模型
    """

    def __init__(self):
        # 金融领域词典
        self.vocab = [
            "金融", "AI", "智能", "投资", "风控", "市场",
            "增长", "分析", "服务", "数据", "技术", "银行",
            "证券", "保险", "客服", "合规", "报告", "规模"
        ]
        self.vocab_size = len(self.vocab)

    def _tokenize(self, text: str) -> List[str]:
        """简单分词"""
        chars = list(text)
        words = []
        current = ""
        for char in text:
            if '\u4e00' <= char <= '\u9fff':  # 中文字符
                if current:
                    words.append(current)
                    current = ""
                words.append(char)
            else:
                current += char
        if current:
            words.append(current)
        return words

    def embed_text(self, text: str) -> List[float]:
        """把文本转成向量（词频 TF-IDF 简化版）"""
        words = self._tokenize(text)
        vector = [0.0] * self.vocab_size

        for word in words:
            if word in self.vocab:
                idx = self.vocab.index(word)
                vector[idx] += 1.0

        # L2 归一化
        magnitude = math.sqrt(sum(v * v for v in vector))
        if magnitude > 0:
            vector = [v / magnitude for v in vector]

        return vector

    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度"""
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        return dot_product

print("=" * 60)
print("Step 2: 向量化（Embedding）- 数学原理演示")
print("=" * 60)

embedder = NaiveEmbedding()

# 对每个 Chunk 进行向量化
chunk_embeddings = []
for i, chunk in enumerate(chunks):
    vec = embedder.embed_text(chunk)
    chunk_embeddings.append((i, vec))
    print(f"Chunk {i} 向量: {[round(v, 3) for v in vec[:5]]}...")

# ─────────────────────────────────────────────────────────────
# 第三部分：检索（Retrieval）
# ─────────────────────────────────────────────────────────────

class SimpleRetriever:
    """简化检索器 - 向量相似度检索"""

    def __init__(self, chunks: List[str], embedder):
        self.chunks = chunks
        self.embedder = embedder
        # 预先计算所有 Chunk 的向量
        self.chunk_vectors = [
            embedder.embed_text(chunk) for chunk in chunks
        ]

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[int, str, float]]:
        """
        检索最相关的 Top-K 个 Chunk
        返回: (chunk_index, chunk_content, similarity_score)
        """
        # 1. 把 query 转成向量
        query_vector = self.embedder.embed_text(query)

        # 2. 计算与所有 Chunk 的相似度
        results = []
        for i, chunk_vec in enumerate(self.chunk_vectors):
            sim = self.embedder.cosine_similarity(query_vector, chunk_vec)
            results.append((i, self.chunks[i], sim))

        # 3. 排序取 Top-K
        results.sort(key=lambda x: x[2], reverse=True)
        return results[:top_k]

print()
print("=" * 60)
print("Step 3: 检索（Retrieval）")
print("=" * 60)

retriever = SimpleRetriever(chunks, embedder)

# 模拟用户查询
queries = [
    "AI在金融领域有哪些应用？",
    "金融科技市场规模有多大？",
    "智能风控是什么？"
]

for query in queries:
    print(f"\n查询: {query}")
    print("-" * 40)
    results = retriever.retrieve(query, top_k=2)
    for idx, content, score in results:
        print(f"  Chunk {idx} (相似度: {score:.3f}): {content[:50]}...")

# ─────────────────────────────────────────────────────────────
# 第四部分：生成（Generation）- 伪代码演示
# ─────────────────────────────────────────────────────────────

def build_rag_prompt(user_question: str, retrieved_chunks: List[str]) -> str:
    """
    构建 RAG Prompt
    把用户问题 + 检索到的上下文组合成最终 Prompt
    """
    context = "\n\n".join([
        f"资料{i+1}:\n{chunk}"
        for i, chunk in enumerate(retrieved_chunks)
    ])

    prompt = f"""你是一个专业的金融科技分析师。基于以下参考资料回答用户问题。
如果资料中没有相关信息，请如实说明，不要编造。

参考资料：
---
{context}
---

用户问题：{user_question}

请基于以上资料回答："""

    return prompt

print()
print("=" * 60)
print("Step 4: 生成（Generation）- Prompt 构建演示")
print("=" * 60)

# 演示查询
demo_query = "2024年金融科技投入增长情况如何？"
top_chunks = [content for _, content, _ in retriever.retrieve(demo_query, top_k=2)]
final_prompt = build_rag_prompt(demo_query, top_chunks)

print(f"用户问题: {demo_query}")
print()
print("=" * 40)
print("发送给 LLM 的完整 Prompt:")
print("=" * 40)
print(final_prompt)

print()
print("=" * 60)
print("💡 实际项目中，上面这个 Prompt 会发给 GPT-4 / Qwen / GLM 等模型")
print("   模型基于 Context + 自身知识生成最终回答")
print("=" * 60)
