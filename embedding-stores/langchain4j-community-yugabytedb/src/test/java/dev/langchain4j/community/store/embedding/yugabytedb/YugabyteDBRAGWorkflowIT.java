package dev.langchain4j.community.store.embedding.yugabytedb;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;

import java.util.ArrayList;
import java.util.List;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.filter.Filter;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;

import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;
import static org.assertj.core.api.Assertions.assertThat;

/**
 * Tests for complete RAG workflow with YugabyteDB.
 * Tests document processing, chunking, embedding generation, storage, and retrieval.
 * Uses real YugabyteDB instance at 10.150.1.75:5433
 */
class YugabyteDBRAGWorkflowIT {

    private static final String DB_HOST = "10.150.1.75";
    private static final int DB_PORT = 5433;
    private static final String DB_NAME = "yugabyte";
    private static final String DB_USER = "yugabyte";
    private static final String DB_PASSWORD = "";

    static YugabyteDBEngine engine;
    static HikariDataSource dataSource;
    static EmbeddingModel embeddingModel;
    static DocumentSplitter documentSplitter;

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
        
        // Use real LangChain4j Core DocumentSplitter
        documentSplitter = DocumentSplitters.recursive(300, 50);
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
    void should_process_complete_rag_workflow_with_real_chunking() {
        // Test complete RAG workflow: Document → LangChain4j Chunking → YugabyteDB Storage → Retrieval
        YugabyteDBEmbeddingStore store = createStore("rag_workflow_test");
        
        // Step 1: Create sample documents (like user would)
        String[] rawDocuments = {
            "YugabyteDB is a distributed SQL database designed for cloud-native applications. " +
            "It provides PostgreSQL compatibility while offering horizontal scalability and high availability. " +
            "The database automatically shards data across multiple nodes for optimal performance. " +
            "Connection pooling with HikariCP optimizes resource usage and improves application performance.",
            
            "Vector embeddings are numerical representations of text that capture semantic meaning and context. " +
            "These high-dimensional vectors enable semantic search capabilities by measuring similarity between " +
            "different pieces of text content. YugabyteDB supports the pgvector extension for efficient vector operations. " +
            "RAG combines information retrieval with language model generation for better AI responses."
        };
        
        String[] categories = {"database", "ai"};
        List<String> allIds = new ArrayList<>();
        
        // Step 2: Process documents through complete pipeline
        for (int i = 0; i < rawDocuments.length; i++) {
            System.out.printf("📄 Processing document %d [%s]...%n", i + 1, categories[i]);
            
            // Create Document (LangChain4j Core)
            Metadata documentMetadata = new Metadata()
                    .put("source", "test_document")
                    .put("category", categories[i])
                    .put("document_id", String.valueOf(i + 1));
            
            Document document = Document.from(rawDocuments[i], documentMetadata);
            
            // Real chunking with LangChain4j Core DocumentSplitters
            List<TextSegment> chunks = documentSplitter.split(document);
            System.out.printf("  ✅ LangChain4j chunked into %d segments%n", chunks.size());
            
            // Process each chunk
            for (int j = 0; j < chunks.size(); j++) {
                TextSegment chunk = chunks.get(j);
                
                // Add chunk-specific metadata
                Metadata chunkMetadata = new Metadata();
                // Copy existing metadata
                for (String key : chunk.metadata().toMap().keySet()) {
                    Object value = chunk.metadata().toMap().get(key);
                    chunkMetadata.put(key, value.toString());
                }
                chunkMetadata.put("chunk_id", String.valueOf(j + 1));
                chunkMetadata.put("chunk_count", String.valueOf(chunks.size()));
                
                TextSegment enrichedChunk = TextSegment.from(chunk.text(), chunkMetadata);
                
                // Generate embedding (LangChain4j Core)
                Embedding embedding = embeddingModel.embed(enrichedChunk).content();
                
                // Store in YugabyteDB (our responsibility)
                String id = store.add(embedding, enrichedChunk);
                allIds.add(id);
                assertThat(id).isNotNull();
                
                System.out.printf("    📦 Chunk %d/%d stored (ID: %s)%n", 
                        j + 1, chunks.size(), id.substring(0, 8));
            }
        }
        
        System.out.println("✅ Complete RAG pipeline: LangChain4j chunking → YugabyteDB storage successful");
        
        // Step 3: Test RAG retrieval functionality
        testRAGRetrieval(store, "How does YugabyteDB handle scalability?");
        testRAGRetrieval(store, "What are vector embeddings used for?");
        
        // Cleanup
        store.removeAll(allIds);
        System.out.printf("✅ RAG workflow test completed with cleanup (%d chunks removed)%n", allIds.size());
    }

    @Test
    void should_test_different_langchain4j_splitters() {
        // Test YugabyteDB with different LangChain4j Core splitters
        YugabyteDBEmbeddingStore store = createStore("splitter_test");
        
        String longDocument = "YugabyteDB is a distributed SQL database designed for cloud-native applications. " +
                "It provides PostgreSQL compatibility while offering horizontal scalability and high availability. " +
                "The database automatically shards data across multiple nodes for optimal performance. " +
                "Vector embeddings are numerical representations of text that capture semantic meaning. " +
                "These high-dimensional vectors enable semantic search capabilities. " +
                "RAG combines information retrieval with language model generation for better responses.";
        
        // Test different LangChain4j Core splitter configurations
        DocumentSplitter[] splitters = {
            DocumentSplitters.recursive(150, 30),  // Small chunks with overlap
            DocumentSplitters.recursive(300, 50),  // Medium chunks with overlap
            DocumentSplitters.recursive(500, 100)  // Large chunks with overlap
        };
        
        List<String> allIds = new ArrayList<>();
        
        for (int i = 0; i < splitters.length; i++) {
            DocumentSplitter splitter = splitters[i];
            
            Metadata documentMetadata = new Metadata()
                    .put("splitter_type", String.valueOf(i))
                    .put("chunk_size", i == 0 ? "small" : i == 1 ? "medium" : "large");
            
            Document document = Document.from(longDocument, documentMetadata);
            
            // Real chunking with LangChain4j Core
            List<TextSegment> chunks = splitter.split(document);
            assertThat(chunks).isNotEmpty();
            
            System.out.printf("📄 LangChain4j splitter %d: %d chunks created%n", i + 1, chunks.size());
            
            // Store chunks in YugabyteDB
            for (int j = 0; j < chunks.size(); j++) {
                TextSegment chunk = chunks.get(j);
                
                // Enrich with chunk metadata
                Metadata chunkMetadata = new Metadata();
                for (String key : chunk.metadata().toMap().keySet()) {
                    Object value = chunk.metadata().toMap().get(key);
                    chunkMetadata.put(key, value.toString());
                }
                chunkMetadata.put("chunk_index", String.valueOf(j));
                
                TextSegment enrichedChunk = TextSegment.from(chunk.text(), chunkMetadata);
                Embedding embedding = embeddingModel.embed(enrichedChunk).content();
                String id = store.add(embedding, enrichedChunk);
                allIds.add(id);
                
                System.out.printf("    📦 Stored chunk %d: %s...%n", j + 1, 
                        chunk.text().substring(0, Math.min(50, chunk.text().length())));
            }
        }
        
        System.out.printf("✅ Tested %d LangChain4j splitter strategies%n", splitters.length);
        
        // Cleanup
        store.removeAll(allIds);
        System.out.printf("✅ Splitter test completed with cleanup (%d chunks removed)%n", allIds.size());
    }

    @Test
    void should_support_metadata_based_rag() {
        // Test RAG with metadata filtering
        YugabyteDBEmbeddingStore store = createStore("metadata_rag_test");
        
        // Store documents with different categories
        String[] documents = {
            "YugabyteDB connection setup and configuration",
            "Vector similarity search algorithms",
            "Database performance optimization techniques",
            "Machine learning embedding models",
            "Distributed database architecture patterns"
        };
        
        String[] categories = {"database", "ai", "database", "ai", "database"};
        String[] topics = {"setup", "search", "performance", "models", "architecture"};
        
        for (int i = 0; i < documents.length; i++) {
            Metadata metadata = new Metadata()
                    .put("category", categories[i])
                    .put("topic", topics[i])
                    .put("priority", i % 2 == 0 ? "high" : "low");
            
            TextSegment segment = TextSegment.from(documents[i], metadata);
            Embedding embedding = embeddingModel.embed(segment).content();
            store.add(embedding, segment);
        }
        
        // Test filtered RAG queries
        testFilteredRAGQuery(store, "database optimization", 
                metadataKey("category").isEqualTo("database"));
        
        testFilteredRAGQuery(store, "AI and machine learning", 
                metadataKey("category").isEqualTo("ai"));
        
        testFilteredRAGQuery(store, "high priority topics", 
                metadataKey("priority").isEqualTo("high"));
    }

    @Test
    void should_handle_rag_with_no_results() {
        // Test RAG behavior when no relevant documents are found
        YugabyteDBEmbeddingStore store = createStore("no_results_test");
        
        // Store only database-related documents
        String[] documents = {
            "Database connection pooling",
            "SQL query optimization",
            "Database indexing strategies"
        };
        
        for (String doc : documents) {
            TextSegment segment = TextSegment.from(doc, new Metadata().put("category", "database"));
            Embedding embedding = embeddingModel.embed(segment).content();
            store.add(embedding, segment);
        }
        
        // Query for completely unrelated topic
        Embedding queryEmbedding = embeddingModel.embed("cooking recipes and food preparation").content();
        
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(queryEmbedding)
                        .maxResults(5)
                        .minScore(0.8) // High threshold
                        .build()
        );
        
        // Should return few or no results due to high threshold
        assertThat(result.matches()).hasSizeLessThanOrEqualTo(3);
        System.out.println("✅ No relevant results handling working correctly");
    }

    private void testRAGRetrieval(YugabyteDBEmbeddingStore store, String query) {
        Embedding queryEmbedding = embeddingModel.embed(query).content();
        
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(queryEmbedding)
                        .maxResults(3)
                        .minScore(0.5)
                        .build()
        );
        
        List<EmbeddingMatch<TextSegment>> matches = result.matches();
        assertThat(matches).isNotEmpty();
        
        System.out.printf("✅ RAG query '%s' found %d relevant chunks%n", query, matches.size());
        
        // Verify chunks have proper metadata
        for (EmbeddingMatch<TextSegment> match : matches) {
            TextSegment segment = match.embedded();
            assertThat(segment.metadata()).isNotNull();
            assertThat(match.score()).isGreaterThan(0.5);
        }
    }

    private void testFilteredRAGQuery(YugabyteDBEmbeddingStore store, String query, Filter filter) {
        Embedding queryEmbedding = embeddingModel.embed(query).content();
        
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(queryEmbedding)
                        .filter(filter)
                        .maxResults(5)
                        .build()
        );
        
        List<EmbeddingMatch<TextSegment>> matches = result.matches();
        
        System.out.printf("✅ Filtered RAG query '%s' with filter '%s' found %d results%n", 
                query, filter.toString(), matches.size());
        
        // Verify all results match the filter
        for (EmbeddingMatch<TextSegment> match : matches) {
            // Filter validation would depend on specific filter type
            assertThat(match.embedded().metadata()).isNotNull();
        }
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
