package com.demo;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.document.parser.TextDocumentParser;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatLanguageModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.retriever_VECTOR_STORE_NOT_IMPORTED;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.List;
import java.util.Map;

/**
 * RAG 完整流程演示（Java + LangChain4j）
 *
 * 完整流程：
 * 1. 加载文档（Document Loading）
 * 2. 切分文档（Text Splitting / Chunking）
 * 3. 向量化（Embedding）
 * 4. 存入向量数据库（Vector Store）
 * 5. 检索（Retrieval）
 * 6. 生成（Generation）
 */
public class RAGDemo {

    // ─────────────────────────────────────────────
    // 第一部分：配置
    // ─────────────────────────────────────────────

    private static final String OPENAI_API_KEY = System.getenv("OPENAI_API_KEY");
    private static final String OPENAI_MODEL = "gpt-4";
    private static final String EMBEDDING_MODEL = "text-embedding-3-small";

    private static final String DOCUMENTS_PATH = "src/main/resources/documents";
    private static final int MAX_CHUNK_SIZE = 500;
    private static final int MAX_CHUNK_OVERLAP = 50;

    // ─────────────────────────────────────────────
    // 第二部分：RAG 核心组件
    // ─────────────────────────────────────────────

    /**
     * 文档加载器 - 从文件系统加载文档
     */
    static class DocumentLoader {
        public List<Document> load(String directoryPath) {
            Path path = Paths.get(directoryPath);
            if (!Files.exists(path)) {
                System.out.println("⚠️ 文档目录不存在，先创建示例文档...");
                return List.of();
            }
            return FileSystemDocumentLoader.loadDocuments(
                path,
                new TextDocumentParser()
            );
        }
    }

    /**
     * 文档切分器 - 递归按字符切分
     */
    static class TextChunker {

        public List<TextSegment> chunk(Document document) {
            String text = document.text();
            return chunkText(text);
        }

        public List<TextSegment> chunkText(String text) {
            // 简单实现：按固定大小切分，允许重叠
            // 实际项目用 RecursiveCharacterTextSplitter 或自定义切分器
            java.util.List<TextSegment> segments = new java.util.ArrayList<>();
            int start = 0;
            int textLength = text.length();

            while (start < textLength) {
                int end = Math.min(start + MAX_CHUNK_SIZE, textLength);
                if (end < textLength && end > MAX_CHUNK_SIZE - MAX_CHUNK_OVERLAP) {
                    // 找到最后一个换行或句号，避免截断句子
                    end = findGoodSplitPoint(text, start, end);
                }
                String chunkText = text.substring(start, end);
                segments.add(TextSegment.from(chunkText));
                start = end - MAX_CHUNK_OVERLAP;
                if (start < 0) start = 0;
            }
            return segments;
        }

        private int findGoodSplitPoint(String text, int start, int end) {
            // 简单实现：找最后一个换行符
            for (int i = end - 1; i >= Math.max(start, end - 100); i--) {
                char c = text.charAt(i);
                if (c == '\n' || c == '.' || c == '。' || c == '！' || c == '？') {
                    return i + 1;
                }
            }
            return end;
        }
    }

    /**
     *  Embedding 服务 - 调用 OpenAI Embedding API
     */
    static class EmbeddingService {
        private final dev.langchain4j.model.embedding.EmbeddingModel model;

        public EmbeddingService(String apiKey) {
            this.model = OpenAiEmbeddingModel.builder()
                    .apiKey(apiKey)
                    .modelName(EMBEDDING_MODEL)
                    .timeout(Duration.ofSeconds(60))
                    .build();
        }

        public Embedding embed(String text) {
            Response<Embedding> response = model.embed(text);
            return response.content();
        }

        public List<Embedding> embedAll(List<String> texts) {
            return texts.stream()
                    .map(this::embed)
                    .toList();
        }
    }

    /**
     * 向量存储 - 内存版（演示用，生产用 Milvus / Chroma / PGVector）
     */
    static class VectorStoreService {
        private final EmbeddingStore<TextSegment> store;

        public VectorStoreService() {
            this.store = new InMemoryEmbeddingStore<>();
        }

        public void add(List<Embedding> embeddings, List<TextSegment> segments) {
            store.add(embeddings, segments);
        }

        public EmbeddingSearchResult<TextSegment> search(String query, int topK, Embedding queryEmbedding) {
            return store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(queryEmbedding)
                        .maxResults(topK)
                        .build()
            );
        }
    }

    /**
     * RAG 引擎 - 把检索和生成串起来
     */
    static class RAGEngine {
        private final EmbeddingService embeddingService;
        private final VectorStoreService vectorStoreService;
        private final ChatLanguageModel chatModel;

        public RAGEngine(String apiKey) {
            this.embeddingService = new EmbeddingService(apiKey);
            this.vectorStoreService = new VectorStoreService();
            this.chatModel = OpenAiChatModel.builder()
                    .apiKey(apiKey)
                    .modelName(OPENAI_MODEL)
                    .temperature(0.0)
                    .timeout(Duration.ofSeconds(60))
                    .build();
        }

        /**
         * 索引文档（文档 → 切分 → 向量化 → 存入向量库）
         */
        public void indexDocuments(List<Document> documents) {
            TextChunker chunker = new TextChunker();
            java.util.List<TextSegment> allSegments = new java.util.ArrayList<>();
            java.util.List<Embedding> allEmbeddings = new java.util.ArrayList<>();

            System.out.println("📄 开始处理文档...");
            for (Document doc : documents) {
                List<TextSegment> segments = chunker.chunk(doc);
                System.out.println($"  文档切分成 {segments.size()} 个 Chunk");

                for (TextSegment segment : segments) {
                    Embedding embedding = embeddingService.embed(segment.text());
                    allSegments.add(segment);
                    allEmbeddings.add(embedding);
                }
            }

            System.out.println("💾 存入向量数据库...");
            vectorStoreService.add(allEmbeddings, allSegments);
            System.out.println("✅ 索引完成！共 " + allSegments.size() + " 个 Chunk\n");
        }

        /**
         * 检索 - 找到最相关的 K 个 Chunk
         */
        public List<String> retrieve(String query, int topK) {
            Embedding queryEmbedding = embeddingService.embed(query);
            EmbeddingSearchResult<TextSegment> result =
                    vectorStoreService.search(query, topK, queryEmbedding);

            return result.content().stream()
                    .map(cs -> cs.text())
                    .toList();
        }

        /**
         * 生成 - 基于检索结果生成回答
         */
        public String generate(String userQuestion, List<String> retrievedContexts) {
            String context = String.join("\n\n",
                    retrievedContexts.stream()
                            .map(c -> "资料:\n" + c)
                            .toArray(String[]::new)
            );

            String prompt = String.format("""
                你是一个专业的金融科技分析师。基于以下参考资料回答用户问题。
                如果资料中没有相关信息，请如实说明，不要编造。

                参考资料：
                ---
                %s
                ---

                用户问题：%s

                请基于以上资料回答：
                """, context, userQuestion);

            return chatModel.chat(prompt).text();
        }

        /**
         * 完整的 RAG 流程：检索 + 生成
         */
        public String rag(String userQuestion, int topK) {
            System.out.println("🔍 正在检索相关资料...");
            List<String> contexts = retrieve(userQuestion, topK);
            System.out.println("✅ 检索到 " + contexts.size() + " 条相关资料");

            System.out.println("🤖 正在生成回答...");
            String answer = generate(userQuestion, contexts);
            return answer;
        }
    }

    // ─────────────────────────────────────────────
    // 第三部分：演示入口
    // ─────────────────────────────────────────────

    public static void main(String[] args) {
        if (OPENAI_API_KEY == null || OPENAI_API_KEY.isEmpty()) {
            System.out.println("⚠️ 请设置环境变量 OPENAI_API_KEY");
            System.out.println("export OPENAI_API_KEY=sk-xxxxx   # Linux/macOS");
            System.out.println("$env:OPENAI_API_KEY='sk-xxxxx'   # Windows PowerShell");
            return;
        }

        RAGEngine ragEngine = new RAGEngine(OPENAI_API_KEY);

        // ── 准备金融文档示例 ──
        List<Document> demoDocuments = List.of(
            Document.from("""
                2024年中国金融科技发展报告（节选）

                一、行业整体情况
                根据中国金融科技发展报告，2024年银行业金融科技投入同比增长23%，
                保险业同比增长35%，证券业同比增长41%。预计到2025年，
                中国金融科技市场规模将达到3万亿元。

                二、AI在金融领域的应用
                1. 智能风控：利用机器学习实时监控交易异常，识别欺诈行为，
                   某头部银行通过AI风控系统将欺诈损失降低了60%。
                2. 智能投研：自动分析海量研报和公告，生成投资建议，
                   将分析师的工作效率提升3-5倍。
                3. 智能客服：7×24小时为客户提供个性化服务，
                   某券商智能客服月均处理咨询量超过100万次。
                4. 合规审查自动化：自动检查业务操作的合规性，
                   将合规审查时间从3天缩短到2小时。

                三、技术趋势
                大语言模型(LLM)在金融领域的落地主要体现在RAG系统构建、
                智能问答、报告自动生成等方向。
                """),

            Document.from("""
                金融科技技术架构指南

                一、系统架构分层
                1. 应用层：AI能力封装（对话机器人、文档分析、风险预警）
                2. 平台层：模型服务、向量数据库、特征工程
                3. 基础层：GPU算力、存储、网络

                二、向量数据库选型
                - Milvus：开源，国产，适合大规模向量检索
                - Chroma：轻量，适合中小规模
                - PGVector：PostgreSQL扩展，适合已有PG团队

                三、RAG系统核心组件
                - 文档解析：PDF/TXT/Markdown
                - 切分策略：RecursiveCharacterTextSplitter
                - Embedding：text-embedding-3-small / bge-large-zh
                - 检索优化：混合检索 + Rerank
                """)
        );

        // ── 索引文档 ──
        System.out.println("=".repeat(60));
        System.out.println("📚 RAG 演示 - 金融文档问答系统");
        System.out.println("=".repeat(60));
        System.out.println();
        ragEngine.indexDocuments(demoDocuments);

        // ── 演示问答 ──
        String[] questions = {
            "2024年金融科技投入增长情况如何？",
            "AI在金融风控领域有哪些应用？",
            "RAG系统需要哪些核心组件？"
        };

        for (String question : questions) {
            System.out.println("\n" + "=".repeat(60));
            System.out.println("❓ 用户问题: " + question);
            System.out.println("=".repeat(60));
            String answer = ragEngine.rag(question, 3);
            System.out.println("\n📝 回答:\n" + answer);
        }
    }
}
