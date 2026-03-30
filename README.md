# RAG 学习路线 - 第一阶段

> 从零搞懂 RAG 原理 + 手动实现一遍

## 📁 目录结构

```
D:\ai-code\RAG-learning\
├── README.md                        ← 你在这里
├── docs/
│   └── 01-RAG原理详解.md             ← 理论学习
├── python-demo/
│   └── 01_rag_core_concepts.py      ← Python 原理演示（可运行）
└── java-demo/
    ├── pom.xml                      ← Maven 依赖
    └── src/main/java/com/demo/
        └── RAGDemo.java             ← Java 完整 RAG 实现
```

---

## 🗺️ 学习路径（建议 2-4 周）

```
Week 1: 理论 + Python 原理演示
├── 📖 docs/01-RAG原理详解.md（必读 2-3 遍）
├── 🐍 python-demo/01_rag_core_concepts.py（跑一遍）
└── 📝 理解 RAG 四步流程：文档切分 → 向量化 → 检索 → 生成

Week 2: Java 实现 RAG
├── 📖 跑通 java-demo/RAGDemo.java
├── 🔧 替换成自己的文档（放 resources/documents/）
└── 🎯 理解 LangChain4j 的 EmbeddingStore 抽象

Week 3: 深入检索优化
├── 🔍 混合检索（向量 + BM25）
├── 🔄 Rerank 模型
├── ✏️ Query 改写
└── 📊 评估召回率

Week 4: 生产级扩展
├── 🗄️ 切换到 Milvus / Chroma 向量数据库
├── 📄 接入真实文档解析（PDF / Excel / Markdown）
├── 🔧 Embedding 模型换成开源（BGE / M3E）
└── 🚀 性能优化（批处理、缓存）
```

---

## 🚀 快速开始

### Python 演示（先跑起来）

```bash
# 安装依赖
pip install langchain langchain-openai chromadb

# 设置 API Key
export OPENAI_API_KEY=sk-xxxxx

# 运行
cd D:\ai-code\RAG-learning\python-demo
python 01_rag_core_concepts.py
```

### Java 演示（与你的 LangChain4j ReAct 项目结合）

```bash
# 编译
cd D:\ai-code\RAG-learning\java-demo
mvn compile

# 运行
mvn exec:java -Dexec.mainClass="com.demo.RAGDemo"
```

---

## 📖 理论重点（面试必问）

### RAG 四步流程
```
文档 → 切分(Chunking) → 向量化(Embedding) → 存入VectorDB
                                                  ↓
用户问题 → 向量化 → ANN检索 → 找到Top-K相关Chunk
                                        ↓
                              组合成Prompt → LLM生成回答
```

### 三大痛点
| 痛点 | 本质 | 解决方向 |
|------|------|---------|
| 检索不到 | query 和 doc 用词差异 | Query改写、混合检索 |
| 上下文太长 | Token 成本高 | Top-K控制、压缩 |
| LLM 仍胡编 | 检索质量差 | Rerank、拒答机制 |

### 金融场景特殊处理
- 表格数据 → 结构化存储，不切散
- 数字精度 → 元数据过滤 + 拒答
- 术语差异 → 金融领域 Embedding

---

## 🔧 扩展阅读

| 主题 | 资料 |
|------|------|
| LangChain4j 官方文档 | https://docs.langchain4j.dev/ |
| Spring AI Alibaba | https://springdoc.cn/spring-ai-alibaba/ |
| Milvus 向量数据库 | https://milvus.io/docs |
| BGE Embedding | https://github.com/FlagOpen/FlagEmbedding |
| RAG 评估框架 | https://github.com/explodinggradients/ragas |

---

## 🎯 下一步

学完 RAG 基础后，进入：
- **Agent 开发**（把 RAG 作为 Tool 接入 Agent，跟你之前学的 ReAct 对接）
- **Spring AI Alibaba**（更适合中国开发者，与 Java 生态深度集成）


包含内容
文件  内容  难度
01-RAG原理详解.md   RAG 四步流程 + 金融场景痛点 + 框架选型    ⭐ 理论
01_rag_core_concepts.py Python 手写：Chunking → Embedding → 检索 → Prompt 构建 ⭐⭐ 原理演示
RAGDemo.java    Java + LangChain4j 完整 RAG：文档加载 → 切分 → 向量存储 → 检索 → 生成    ⭐⭐⭐ 实战
学习建议顺序
Copy
① 读 docs/01-RAG原理详解.md（理论，搞清楚每步在干什么）
       ↓
② 跑 python-demo/01_rag_core_concepts.py（看数学原理演示）
       ↓
③ 编译运行 java-demo/RAGDemo.java（跑通完整流程）
       ↓
④ 替换 documents/ 下的文档为自己的金融文档
       ↓
⑤ 开始 Week 2：接入 Milvus + 真实 PDF 解析
RAGDemo.java 核心流程（对照看）
Copy
┌─────────────────────────────────────────────────────┐
│  indexDocuments()      ← 文档 → 切分 → 向量 → 存储   │
│                                                       │
│  retrieve()             ← Query → 向量 → Top-K 检索   │
│                                                       │
│  generate()             ← Prompt + Context → LLM      │
│                                                       │
│  rag()                  ← 完整流程串起来               │
└─────────────────────────────────────────────────────┘
设置好 OPENAI_API_KEY，直接 mvn compile exec:java 就能跑起来。有问题随时问 🙌