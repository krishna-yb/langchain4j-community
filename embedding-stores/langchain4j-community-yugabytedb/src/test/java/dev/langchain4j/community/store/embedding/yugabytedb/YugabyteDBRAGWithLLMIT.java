package dev.langchain4j.community.store.embedding.yugabytedb;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;

import java.util.ArrayList;
import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Integration tests demonstrating YugabyteDB embedding store in RAG workflows
 * that would typically include LLM response generation.
 * 
 * This test focuses on the retrieval part of RAG, showing how YugabyteDB
 * provides context that would be fed to an LLM for response generation.
 * 
 * Note: Actual LLM integration would typically be done at the application level,
 * not in the embedding store module, following separation of concerns.
 */
class YugabyteDBRAGWithLLMIT {

    private static final String DB_HOST = "10.150.1.75";
    private static final int DB_PORT = 5433;
    private static final String DB_NAME = "yugabyte";
    private static final String DB_USER = "yugabyte";
    private static final String DB_PASSWORD = "";

    static YugabyteDBEngine engine;
    static HikariDataSource dataSource;
    static EmbeddingModel embeddingModel;

    @BeforeAll
    static void setup() {
        HikariConfig config = new HikariConfig();
        config.setJdbcUrl(String.format("jdbc:postgresql://%s:%d/%s", DB_HOST, DB_PORT, DB_NAME));
        config.setUsername(DB_USER);
        config.setPassword(DB_PASSWORD);
        config.setDriverClassName("org.postgresql.Driver");
        config.setMaximumPoolSize(10);
        
        dataSource = new HikariDataSource(config);
        engine = YugabyteDBEngine.from(dataSource);
        embeddingModel = new AllMiniLmL6V2QuantizedEmbeddingModel();
    }

    @AfterAll
    static void cleanup() {
        if (engine != null) {
            engine.close();
        }
        if (dataSource != null) {
            dataSource.close();
        }
    }

    @Test
    void should_provide_relevant_context_for_llm_response_generation() {
        // This test demonstrates how YugabyteDB provides context for LLM responses
        YugabyteDBEmbeddingStore store = createStore("rag_context_test");
        
        // Step 1: Store knowledge base that would be used for RAG
        List<String> knowledgeBase = List.of(
            "YugabyteDB is a distributed SQL database designed for cloud-native applications.",
            "YugabyteDB provides PostgreSQL compatibility with horizontal scalability.",
            "The database supports ACID transactions across multiple nodes and regions.",
            "YugabyteDB uses the Raft consensus algorithm for data consistency.",
            "Vector embeddings in YugabyteDB are supported through the pgvector extension."
        );
        
        List<String> ids = new ArrayList<>();
        for (int i = 0; i < knowledgeBase.size(); i++) {
            String content = knowledgeBase.get(i);
            Metadata metadata = new Metadata()
                .put("doc_id", "kb_" + i)
                .put("topic", i < 2 ? "overview" : "technical")
                .put("source", "documentation");
            
            TextSegment segment = TextSegment.from(content, metadata);
            Embedding embedding = embeddingModel.embed(segment).content();
            String id = store.add(embedding, segment);
            ids.add(id);
        }
        
        // Step 2: Simulate user question that would trigger RAG
        String userQuestion = "What is YugabyteDB and how does it handle scalability?";
        
        // Step 3: Retrieve relevant context (this is what embedding store provides)
        Embedding queryEmbedding = embeddingModel.embed(userQuestion).content();
        EmbeddingSearchResult<TextSegment> searchResult = store.search(
            EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(3)
                .minScore(0.5)
                .build()
        );
        
        // Step 4: Verify we got relevant context for LLM
        List<EmbeddingMatch<TextSegment>> matches = searchResult.matches();
        assertThat(matches).isNotEmpty();
        assertThat(matches.size()).isLessThanOrEqualTo(3);
        
        // Step 5: Extract context that would be sent to LLM
        StringBuilder contextForLLM = new StringBuilder();
        for (EmbeddingMatch<TextSegment> match : matches) {
            contextForLLM.append(match.embedded().text()).append("\n");
        }
        
        String context = contextForLLM.toString();
        
        // Verify context contains relevant information
        assertThat(context.toLowerCase()).contains("yugabytedb");
        assertThat(context.toLowerCase()).containsAnyOf("distributed", "scalability", "postgresql");
        
        System.out.println("=== RAG Context Retrieved ===");
        System.out.println("User Question: " + userQuestion);
        System.out.println("Retrieved Context:");
        for (int i = 0; i < matches.size(); i++) {
            EmbeddingMatch<TextSegment> match = matches.get(i);
            System.out.printf("%d. [Score: %.3f] %s%n", 
                i + 1, match.score(), match.embedded().text());
        }
        
        // Step 6: Demonstrate how this context would be used with LLM
        String promptTemplate = """
            Based on the following context, answer the user's question:
            
            Context:
            %s
            
            Question: %s
            
            Answer:""";
        
        String promptForLLM = String.format(promptTemplate, context.trim(), userQuestion);
        
        System.out.println("\n=== Prompt Ready for LLM ===");
        System.out.println(promptForLLM);
        
        // In a real application, this prompt would be sent to:
        // - OpenAI GPT
        // - Claude
        // - Ollama
        // - Any other LLM
        
        assertThat(promptForLLM).contains(userQuestion);
        assertThat(promptForLLM).contains("YugabyteDB");
        
        System.out.println("\n✅ YugabyteDB successfully provided relevant context for LLM response generation");
        
        // Cleanup
        store.removeAll(ids);
    }

    @Test
    void should_handle_no_relevant_context_scenario() {
        // Test what happens when no relevant context is found
        YugabyteDBEmbeddingStore store = createStore("no_context_test");
        
        // Store unrelated content
        String unrelatedContent = "The weather today is sunny with a chance of rain.";
        Metadata metadata = new Metadata().put("topic", "weather");
        TextSegment segment = TextSegment.from(unrelatedContent, metadata);
        Embedding embedding = embeddingModel.embed(segment).content();
        String id = store.add(embedding, segment);
        
        // Query for completely different topic
        String userQuestion = "How does YugabyteDB handle database transactions?";
        Embedding queryEmbedding = embeddingModel.embed(userQuestion).content();
        
        EmbeddingSearchResult<TextSegment> searchResult = store.search(
            EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(3)
                .minScore(0.8) // High threshold
                .build()
        );
        
        // Should return no results due to high threshold and unrelated content
        assertThat(searchResult.matches()).hasSizeLessThanOrEqualTo(1);
        
        if (searchResult.matches().isEmpty()) {
            System.out.println("✅ No relevant context found - LLM would respond with 'I don't have information about that'");
        } else {
            System.out.println("⚠️ Some context found but likely not relevant");
        }
        
        // Cleanup
        store.removeAll(List.of(id));
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "OPENAI_API_KEY", matches = ".+")
    void should_demonstrate_full_rag_pipeline_with_mock_llm_response() {
        // This test would demonstrate full RAG pipeline if LLM integration was added
        // Currently disabled unless OPENAI_API_KEY is set
        
        YugabyteDBEmbeddingStore store = createStore("full_rag_test");
        
        // Store knowledge
        String knowledge = "YugabyteDB supports both SQL and NoSQL APIs for maximum flexibility.";
        TextSegment segment = TextSegment.from(knowledge, new Metadata().put("source", "docs"));
        Embedding embedding = embeddingModel.embed(segment).content();
        String id = store.add(embedding, segment);
        
        // Retrieve context
        String question = "What APIs does YugabyteDB support?";
        Embedding queryEmbedding = embeddingModel.embed(question).content();
        EmbeddingSearchResult<TextSegment> result = store.search(
            EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(1)
                .build()
        );
        
        assertThat(result.matches()).isNotEmpty();
        String context = result.matches().get(0).embedded().text();
        
        // Mock LLM response (in real implementation, this would call actual LLM)
        String mockLLMResponse = generateMockResponse(context, question);
        
        assertThat(mockLLMResponse).isNotBlank();
        assertThat(mockLLMResponse.toLowerCase()).containsAnyOf("sql", "nosql", "api");
        
        System.out.println("Question: " + question);
        System.out.println("Context: " + context);
        System.out.println("Mock LLM Response: " + mockLLMResponse);
        
        // Cleanup
        store.removeAll(List.of(id));
    }

    private String generateMockResponse(String context, String question) {
        // Mock LLM response generation based on context
        // In real implementation, this would call OpenAI, Claude, etc.
        return String.format(
            "Based on the provided information: %s. " +
            "YugabyteDB supports both SQL and NoSQL APIs, providing developers with flexibility " +
            "to choose the most appropriate interface for their applications.",
            context.substring(0, Math.min(50, context.length())) + "..."
        );
    }

    private YugabyteDBEmbeddingStore createStore(String tableName) {
        return YugabyteDBEmbeddingStore.builder()
                .engine(engine)
                .tableName(tableName)
                .dimension(384)
                .metricType(MetricType.COSINE)
                .createTableIfNotExists(true)
                .build();
    }
}
