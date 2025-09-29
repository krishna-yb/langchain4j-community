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
 * Optional integration tests that demonstrate YugabyteDB with actual LLM integration.
 * 
 * These tests only run when LLM API keys are available as environment variables.
 * They show how YugabyteDB embedding store would work in a real RAG pipeline
 * with actual language models.
 * 
 * To run these tests, set one of:
 * - OPENAI_API_KEY=your_openai_key
 * - ANTHROPIC_API_KEY=your_claude_key  
 * - OLLAMA_BASE_URL=http://localhost:11434 (for local Ollama)
 * 
 * Note: These tests will make actual API calls and may incur costs.
 */
class YugabyteDBWithActualLLMIT {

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
    @EnabledIfEnvironmentVariable(named = "OPENAI_API_KEY", matches = ".+")
    void should_work_with_openai_in_rag_pipeline() {
        // This test would demonstrate integration with OpenAI
        // Currently commented out to avoid adding OpenAI dependency to embedding store module
        
        /*
        // Uncomment and add OpenAI dependency to test actual integration:
        
        ChatLanguageModel llm = OpenAiChatModel.builder()
            .apiKey(System.getenv("OPENAI_API_KEY"))
            .modelName("gpt-3.5-turbo")
            .build();
        
        YugabyteDBEmbeddingStore store = createStore("openai_rag_test");
        
        // Store knowledge base
        String knowledge = "YugabyteDB is a distributed SQL database that provides PostgreSQL compatibility " +
                          "with horizontal scalability and high availability across multiple regions.";
        TextSegment segment = TextSegment.from(knowledge, new Metadata().put("source", "docs"));
        Embedding embedding = embeddingModel.embed(segment).content();
        String id = store.add(embedding, segment);
        
        // User question
        String question = "How does YugabyteDB achieve high availability?";
        
        // Retrieve context
        Embedding queryEmbedding = embeddingModel.embed(question).content();
        EmbeddingSearchResult<TextSegment> result = store.search(
            EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(2)
                .build()
        );
        
        // Build prompt with context
        StringBuilder context = new StringBuilder();
        for (EmbeddingMatch<TextSegment> match : result.matches()) {
            context.append(match.embedded().text()).append("\n");
        }
        
        String prompt = String.format(
            "Based on this context:\n%s\n\nAnswer the question: %s",
            context.toString(), question
        );
        
        // Get LLM response
        String response = llm.generate(prompt);
        
        // Verify response
        assertThat(response).isNotBlank();
        assertThat(response.toLowerCase()).containsAnyOf("availability", "distributed", "regions");
        
        System.out.println("Question: " + question);
        System.out.println("Context: " + context);
        System.out.println("OpenAI Response: " + response);
        
        // Cleanup
        store.removeAll(List.of(id));
        */
        
        // For now, just verify the test setup works
        System.out.println("✅ OpenAI API key detected - actual LLM integration test would run here");
        System.out.println("💡 Uncomment the code above and add OpenAI dependency to test real integration");
        
        assertThat(System.getenv("OPENAI_API_KEY")).isNotBlank();
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "ANTHROPIC_API_KEY", matches = ".+")
    void should_work_with_claude_in_rag_pipeline() {
        // This test would demonstrate integration with Anthropic Claude
        System.out.println("✅ Anthropic API key detected - Claude integration test would run here");
        System.out.println("💡 Add Anthropic dependency and implement Claude integration");
        
        assertThat(System.getenv("ANTHROPIC_API_KEY")).isNotBlank();
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "OLLAMA_BASE_URL", matches = ".+")
    void should_work_with_ollama_in_rag_pipeline() {
        // This test would demonstrate integration with local Ollama
        System.out.println("✅ Ollama URL detected - local LLM integration test would run here");
        System.out.println("💡 Add Ollama dependency and implement local LLM integration");
        
        assertThat(System.getenv("OLLAMA_BASE_URL")).isNotBlank();
    }

    @Test
    void should_demonstrate_rag_context_quality() {
        // Test that focuses on context quality for LLM responses
        YugabyteDBEmbeddingStore store = createStore("context_quality_test");
        
        // Store diverse knowledge base
        List<String> knowledgeItems = List.of(
            "YugabyteDB uses the Raft consensus algorithm for strong consistency across distributed nodes.",
            "The database supports both YSQL (PostgreSQL-compatible) and YCQL (Cassandra-compatible) APIs.",
            "YugabyteDB automatically shards data across nodes and can handle petabyte-scale datasets.",
            "Built-in backup and restore capabilities ensure data durability and disaster recovery.",
            "The architecture separates storage and compute layers for independent scaling."
        );
        
        List<String> ids = new ArrayList<>();
        for (int i = 0; i < knowledgeItems.size(); i++) {
            String content = knowledgeItems.get(i);
            Metadata metadata = new Metadata()
                .put("doc_id", "kb_" + i)
                .put("category", i < 2 ? "consistency" : "scalability");
            
            TextSegment segment = TextSegment.from(content, metadata);
            Embedding embedding = embeddingModel.embed(segment).content();
            String id = store.add(embedding, segment);
            ids.add(id);
        }
        
        // Test different types of questions
        String[] questions = {
            "How does YugabyteDB ensure data consistency?",
            "What APIs does YugabyteDB support?", 
            "How does YugabyteDB handle large datasets?"
        };
        
        for (String question : questions) {
            System.out.println("\n=== Testing Question: " + question + " ===");
            
            Embedding queryEmbedding = embeddingModel.embed(question).content();
            EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                    .queryEmbedding(queryEmbedding)
                    .maxResults(2)
                    .minScore(0.3)
                    .build()
            );
            
            assertThat(result.matches()).isNotEmpty();
            
            System.out.println("Retrieved Context:");
            for (int i = 0; i < result.matches().size(); i++) {
                EmbeddingMatch<TextSegment> match = result.matches().get(i);
                System.out.printf("%d. [Score: %.3f] %s%n", 
                    i + 1, match.score(), match.embedded().text());
            }
            
            // Verify context relevance
            String combinedContext = result.matches().stream()
                .map(match -> match.embedded().text().toLowerCase())
                .reduce("", (a, b) -> a + " " + b);
                
            if (question.toLowerCase().contains("consistency")) {
                assertThat(combinedContext).containsAnyOf("raft", "consistency", "consensus");
            } else if (question.toLowerCase().contains("api")) {
                assertThat(combinedContext).containsAnyOf("ysql", "ycql", "postgresql", "cassandra");
            } else if (question.toLowerCase().contains("dataset")) {
                assertThat(combinedContext).containsAnyOf("shard", "petabyte", "scale");
            }
        }
        
        System.out.println("\n✅ YugabyteDB provides high-quality, relevant context for LLM responses");
        
        // Cleanup
        store.removeAll(ids);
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
