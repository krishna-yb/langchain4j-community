package dev.langchain4j.community.store.embedding.yugabytedb;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Performance tests for YugabyteDBEmbeddingStore.
 * Tests bulk operations, concurrent access, and large dataset handling.
 * Uses real YugabyteDB instance at 10.150.1.75:5433
 */
class YugabyteDBEmbeddingStorePerformanceIT {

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
        config.setMaximumPoolSize(20); // Higher pool for performance tests
        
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
    void should_handle_bulk_insertions() {
        // Test bulk insertion performance (like Neo4j)
        YugabyteDBEmbeddingStore store = createStore("bulk_test");
        
        int batchSize = 1000; // Increased like Neo4j (was 100)
        List<Embedding> embeddings = new ArrayList<>();
        List<TextSegment> segments = new ArrayList<>();
        
        System.out.printf("🚀 Preparing %d documents for bulk insertion...%n", batchSize);
        
        // Generate test data
        for (int i = 0; i < batchSize; i++) {
            String text = "Test document " + i + " about various topics and concepts including technology, science, and business domains.";
            Metadata metadata = new Metadata()
                    .put("batch_id", "1")
                    .put("doc_id", String.valueOf(i))
                    .put("category", i % 3 == 0 ? "tech" : i % 3 == 1 ? "science" : "business");
            TextSegment segment = TextSegment.from(text, metadata);
            Embedding embedding = embeddingModel.embed(segment).content();
            
            embeddings.add(embedding);
            segments.add(segment);
        }
        
        // Measure bulk insertion time
        System.out.println("📦 Starting bulk insertion...");
        long startTime = System.currentTimeMillis();
        List<String> ids = store.addAll(embeddings, segments);
        long endTime = System.currentTimeMillis();
        
        assertThat(ids).hasSize(batchSize);
        
        long insertionTime = endTime - startTime;
        System.out.printf("✅ Bulk insertion: %d documents in %d ms (%.2f docs/sec)%n", 
                batchSize, insertionTime, (batchSize * 1000.0) / insertionTime);
        
        // Verify all documents were stored
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(embeddings.get(0))
                        .maxResults(batchSize + 10)
                        .build()
        );
        
        assertThat(result.matches()).hasSizeGreaterThanOrEqualTo(batchSize);
        
        // Cleanup like Neo4j - remove all test data
        System.out.printf("🧹 Cleaning up %d documents...%n", ids.size());
        store.removeAll(ids);
        System.out.println("✅ Cleanup completed");
    }

    @Test
    void should_handle_concurrent_operations() throws InterruptedException {
        // Test concurrent read/write operations (enhanced like Neo4j)
        YugabyteDBEmbeddingStore store = createStore("concurrent_test");
        
        int threadCount = 10; // Increased from 5
        int operationsPerThread = 50; // Increased from 20
        ExecutorService executor = Executors.newFixedThreadPool(threadCount);
        
        System.out.printf("🚀 Starting concurrent test: %d threads × %d ops = %d total operations%n", 
                threadCount, operationsPerThread, threadCount * operationsPerThread);
        
        List<CompletableFuture<List<String>>> futures = new ArrayList<>();
        
        // Concurrent insertions with ID tracking
        long startTime = System.currentTimeMillis();
        for (int t = 0; t < threadCount; t++) {
            final int threadId = t;
            CompletableFuture<List<String>> future = CompletableFuture.supplyAsync(() -> {
                List<String> threadIds = new ArrayList<>();
                for (int i = 0; i < operationsPerThread; i++) {
                    String text = String.format("Thread %d document %d content with detailed information about concurrent processing", threadId, i);
                    Metadata metadata = new Metadata()
                            .put("thread_id", String.valueOf(threadId))
                            .put("operation_id", String.valueOf(i))
                            .put("total_ops", String.valueOf(operationsPerThread));
                    
                    TextSegment segment = TextSegment.from(text, metadata);
                    Embedding embedding = embeddingModel.embed(segment).content();
                    
                    String id = store.add(embedding, segment);
                    threadIds.add(id);
                }
                return threadIds;
            }, executor);
            
            futures.add(future);
        }
        
        // Wait for all operations to complete and collect IDs
        List<String> allIds = new ArrayList<>();
        for (CompletableFuture<List<String>> future : futures) {
            allIds.addAll(future.join());
        }
        long endTime = System.currentTimeMillis();
        
        executor.shutdown();
        executor.awaitTermination(30, TimeUnit.SECONDS);
        
        long concurrentTime = endTime - startTime;
        int totalOperations = threadCount * operationsPerThread;
        
        // Verify total count
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(embeddingModel.embed("test").content())
                        .maxResults(totalOperations + 10)
                        .build()
        );
        
        assertThat(result.matches()).hasSizeGreaterThanOrEqualTo(totalOperations);
        assertThat(allIds).hasSize(totalOperations);
        
        System.out.printf("✅ Concurrent operations: %d threads × %d ops = %d total documents in %d ms (%.2f ops/sec)%n", 
                threadCount, operationsPerThread, totalOperations, concurrentTime, (totalOperations * 1000.0) / concurrentTime);
        
        // Cleanup like Neo4j - remove all test data
        System.out.printf("🧹 Cleaning up %d concurrent operation documents...%n", allIds.size());
        store.removeAll(allIds);
        System.out.println("✅ Concurrent test cleanup completed");
    }

    @Test
    void should_perform_fast_similarity_search() {
        // Test search performance with various result sizes (enhanced like Neo4j)
        YugabyteDBEmbeddingStore store = createStore("search_perf_test");
        
        // Insert larger test dataset like Neo4j
        int datasetSize = 2000; // Increased from 200
        List<Embedding> embeddings = new ArrayList<>();
        List<TextSegment> segments = new ArrayList<>();
        List<String> allIds = new ArrayList<>();
        
        System.out.printf("🚀 Preparing %d documents for search performance test...%n", datasetSize);
        
        for (int i = 0; i < datasetSize; i++) {
            String text = "Performance test document " + i + " with various content and topics including detailed information about " + 
                         (i % 3 == 0 ? "technology and software development" : 
                          i % 3 == 1 ? "scientific research and discoveries" : 
                          "business strategies and market analysis");
            Metadata metadata = new Metadata()
                    .put("category", i % 3 == 0 ? "tech" : i % 3 == 1 ? "science" : "business")
                    .put("doc_id", String.valueOf(i))
                    .put("priority", i % 5 == 0 ? "high" : "normal");
            
            TextSegment segment = TextSegment.from(text, metadata);
            Embedding embedding = embeddingModel.embed(segment).content();
            
            embeddings.add(embedding);
            segments.add(segment);
        }
        
        // Bulk insert all documents
        System.out.println("📦 Inserting dataset for search performance test...");
        long insertStart = System.currentTimeMillis();
        allIds = store.addAll(embeddings, segments);
        long insertEnd = System.currentTimeMillis();
        
        System.out.printf("✅ Dataset inserted: %d documents in %d ms%n", datasetSize, insertEnd - insertStart);
        
        // Test search performance with different result sizes
        int[] resultSizes = {5, 10, 25, 50, 100};
        Embedding queryEmbedding = embeddingModel.embed("technology and science topics").content();
        
        for (int maxResults : resultSizes) {
            long startTime = System.currentTimeMillis();
            
            EmbeddingSearchResult<TextSegment> result = store.search(
                    EmbeddingSearchRequest.builder()
                            .queryEmbedding(queryEmbedding)
                            .maxResults(maxResults)
                            .build()
            );
            
            long endTime = System.currentTimeMillis();
            long searchTime = endTime - startTime;
            
            assertThat(result.matches()).hasSizeLessThanOrEqualTo(maxResults);
            
            System.out.printf("✅ Search performance: %d results from %d docs in %d ms%n", 
                    result.matches().size(), datasetSize, searchTime);
        }
        
        // Cleanup like Neo4j - remove all test data
        System.out.printf("🧹 Cleaning up %d search performance test documents...%n", allIds.size());
        store.removeAll(allIds);
        System.out.println("✅ Search performance test cleanup completed");
    }

    @Test
    void should_handle_large_embeddings() {
        // Test with larger embedding dimensions (simulating different models)
        YugabyteDBEmbeddingStore store = YugabyteDBEmbeddingStore.builder()
                .engine(engine)
                .tableName("large_embedding_test")
                .dimension(768) // Larger dimension like BERT
                .metricType(MetricType.COSINE)
                .createTableIfNotExists(true)
                .build();
        
        // Create larger embedding vectors (increased like Neo4j)
        int largeDocCount = 500; // Increased from 50
        List<Embedding> largeEmbeddings = new ArrayList<>();
        List<TextSegment> largeSegments = new ArrayList<>();
        
        System.out.printf("🚀 Preparing %d large embeddings (768-dimensional)...%n", largeDocCount);
        
        for (int i = 0; i < largeDocCount; i++) {
            // Create 768-dimensional embedding
            float[] vector = new float[768];
            for (int j = 0; j < 768; j++) {
                vector[j] = (float) Math.random();
            }
            
            Embedding embedding = Embedding.from(vector);
            TextSegment segment = TextSegment.from("Large embedding test document " + i + " with high-dimensional vector representation for advanced AI models");
            
            largeEmbeddings.add(embedding);
            largeSegments.add(segment);
        }
        
        // Test bulk insertion with large embeddings
        System.out.println("📦 Inserting large embeddings...");
        long startTime = System.currentTimeMillis();
        List<String> ids = store.addAll(largeEmbeddings, largeSegments);
        long endTime = System.currentTimeMillis();
        
        assertThat(ids).hasSize(largeDocCount);
        
        long insertionTime = endTime - startTime;
        System.out.printf("✅ Large embeddings: %d docs (768-dim) in %d ms (%.2f docs/sec)%n", 
                largeDocCount, insertionTime, (largeDocCount * 1000.0) / insertionTime);
        
        // Test search with large embeddings
        System.out.println("🔍 Testing search performance with large embeddings...");
        startTime = System.currentTimeMillis();
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(largeEmbeddings.get(0))
                        .maxResults(20)
                        .build()
        );
        endTime = System.currentTimeMillis();
        
        assertThat(result.matches()).isNotEmpty();
        System.out.printf("✅ Large embedding search: %d results in %d ms%n", 
                result.matches().size(), endTime - startTime);
        
        // Cleanup like Neo4j - remove all test data
        System.out.printf("🧹 Cleaning up %d large embedding documents...%n", ids.size());
        store.removeAll(ids);
        System.out.println("✅ Large embedding test cleanup completed");
    }

    @Test
    void should_handle_massive_dataset() {
        // Test massive dataset like Neo4j (10,000+ documents)
        YugabyteDBEmbeddingStore store = createStore("massive_test");
        
        int massiveSize = 5000; // Large but reasonable for CI
        System.out.printf("🚀 Preparing massive dataset: %d documents...%n", massiveSize);
        
        // Create embeddings in batches to avoid memory issues
        int batchSize = 1000;
        List<String> allIds = new ArrayList<>();
        long totalInsertTime = 0;
        
        for (int batch = 0; batch < massiveSize / batchSize; batch++) {
            List<Embedding> embeddings = new ArrayList<>();
            List<TextSegment> segments = new ArrayList<>();
            
            System.out.printf("📦 Preparing batch %d/%d (%d documents)...%n", 
                    batch + 1, massiveSize / batchSize, batchSize);
            
            for (int i = 0; i < batchSize; i++) {
                int docId = batch * batchSize + i;
                String text = String.format("Massive test document %d with comprehensive content about %s and related topics", 
                        docId, docId % 4 == 0 ? "database technology" : 
                               docId % 4 == 1 ? "artificial intelligence" :
                               docId % 4 == 2 ? "machine learning algorithms" : 
                               "distributed systems architecture");
                
                Metadata metadata = new Metadata()
                        .put("batch", String.valueOf(batch))
                        .put("doc_id", String.valueOf(docId))
                        .put("category", docId % 4 == 0 ? "database" : "ai")
                        .put("subcategory", String.valueOf(docId % 10));
                
                TextSegment segment = TextSegment.from(text, metadata);
                Embedding embedding = embeddingModel.embed(segment).content();
                
                embeddings.add(embedding);
                segments.add(segment);
            }
            
            // Insert batch
            long batchStart = System.currentTimeMillis();
            List<String> batchIds = store.addAll(embeddings, segments);
            long batchEnd = System.currentTimeMillis();
            
            allIds.addAll(batchIds);
            long batchTime = batchEnd - batchStart;
            totalInsertTime += batchTime;
            
            System.out.printf("✅ Batch %d inserted: %d docs in %d ms (%.2f docs/sec)%n", 
                    batch + 1, batchSize, batchTime, (batchSize * 1000.0) / batchTime);
        }
        
        System.out.printf("✅ Massive dataset complete: %d documents in %d ms (%.2f docs/sec overall)%n", 
                massiveSize, totalInsertTime, (massiveSize * 1000.0) / totalInsertTime);
        
        // Test search performance on massive dataset
        System.out.println("🔍 Testing search on massive dataset...");
        Embedding queryEmbedding = embeddingModel.embed("database and AI technology").content();
        
        long searchStart = System.currentTimeMillis();
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(queryEmbedding)
                        .maxResults(50)
                        .build()
        );
        long searchEnd = System.currentTimeMillis();
        
        assertThat(result.matches()).hasSize(50);
        System.out.printf("✅ Massive dataset search: %d results from %d docs in %d ms%n", 
                result.matches().size(), massiveSize, searchEnd - searchStart);
        
        // Cleanup like Neo4j - remove all test data
        System.out.printf("🧹 Cleaning up massive dataset: %d documents...%n", allIds.size());
        long cleanupStart = System.currentTimeMillis();
        store.removeAll(allIds);
        long cleanupEnd = System.currentTimeMillis();
        
        System.out.printf("✅ Massive dataset cleanup completed in %d ms%n", cleanupEnd - cleanupStart);
    }

    @AfterAll
    static void finalCleanup() {
        // Final cleanup - drop all test tables like Neo4j does
        System.out.println("🧹 Final cleanup - removing all test tables...");
        
        if (engine != null) {
            try (var connection = engine.getConnection();
                 var statement = connection.createStatement()) {
                
                // Drop all test tables
                String[] testTables = {
                    "bulk_test", "concurrent_test", "search_perf_test", 
                    "large_embedding_test", "massive_test"
                };
                
                for (String tableName : testTables) {
                    try {
                        statement.execute("DROP TABLE IF EXISTS " + tableName + " CASCADE");
                        System.out.println("✅ Dropped table: " + tableName);
                    } catch (Exception e) {
                        // Ignore if table doesn't exist
                    }
                }
                
                System.out.println("✅ All test tables cleaned up");
                
            } catch (Exception e) {
                System.err.println("⚠️ Cleanup warning: " + e.getMessage());
            }
        }
        
        // Close connections
        if (engine != null) {
            engine.close();
        }
        if (dataSource != null) {
            dataSource.close();
        }
        
        System.out.println("✅ Final cleanup completed");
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
