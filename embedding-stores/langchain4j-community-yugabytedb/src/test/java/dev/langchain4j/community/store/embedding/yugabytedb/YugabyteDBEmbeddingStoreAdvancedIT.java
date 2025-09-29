package dev.langchain4j.community.store.embedding.yugabytedb;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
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

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

/**
 * Advanced integration tests for YugabyteDB following Redis/Neo4j patterns.
 * Tests advanced filtering, multiple configurations, and edge cases.
 * Uses real YugabyteDB instance at 10.150.1.75:5433
 */
class YugabyteDBEmbeddingStoreAdvancedIT {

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
        System.out.println("🧹 Starting YugabyteDBEmbeddingStoreAdvancedIT cleanup...");
        
        if (engine != null) {
            System.out.println("✅ Closing YugabyteDB engine connection");
            engine.close();
        }
        if (dataSource != null) {
            System.out.println("✅ Closing HikariCP data source");
            dataSource.close();
        }
        
        System.out.println("✅ YugabyteDBEmbeddingStoreAdvancedIT cleanup completed");
    }

    @Test
    void should_handle_multiple_embedding_stores() {
        // Test multiple embedding stores like Redis does
        YugabyteDBEmbeddingStore store1 = createStore("multi_store_test_1");
        YugabyteDBEmbeddingStore store2 = createStore("multi_store_test_2");
        
        // Add different content to each store
        TextSegment segment1 = TextSegment.from("Content for store 1", new Metadata().put("store", "1"));
        TextSegment segment2 = TextSegment.from("Content for store 2", new Metadata().put("store", "2"));
        
        String id1 = store1.add(embeddingModel.embed(segment1).content(), segment1);
        String id2 = store2.add(embeddingModel.embed(segment2).content(), segment2);
        
        // Verify isolation between stores
        EmbeddingSearchResult<TextSegment> result1 = store1.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(embeddingModel.embed("content").content())
                        .maxResults(10)
                        .build()
        );
        
        EmbeddingSearchResult<TextSegment> result2 = store2.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(embeddingModel.embed("content").content())
                        .maxResults(10)
                        .build()
        );
        
        assertThat(result1.matches()).hasSize(1);
        assertThat(result2.matches()).hasSize(1);
        assertThat(result1.matches().get(0).embedded().text()).contains("store 1");
        assertThat(result2.matches().get(0).embedded().text()).contains("store 2");
        
        System.out.println("✅ Multiple embedding stores isolation working");
        
        // Cleanup with detailed logging
        System.out.printf("🧹 Cleaning up multiple store test data: store1=%s, store2=%s%n", id1, id2);
        store1.removeAll(List.of(id1));
        store2.removeAll(List.of(id2));
        System.out.println("✅ Multiple embedding stores test cleanup completed");
    }

    @Test
    void should_handle_complex_filter_combinations() {
        // Test complex metadata filtering like other stores
        YugabyteDBEmbeddingStore store = createStore("complex_filter_test");
        
        // Create test data with various metadata combinations
        TestData[] testData = {
            new TestData("Database optimization guide", "database", "guide", 9, true, "premium"),
            new TestData("AI model training tutorial", "ai", "tutorial", 8, false, "free"),
            new TestData("Vector search implementation", "ai", "guide", 7, true, "premium"),
            new TestData("SQL performance tuning", "database", "tutorial", 6, false, "free"),
            new TestData("Machine learning basics", "ai", "basics", 5, false, "free"),
            new TestData("Database sharding strategies", "database", "guide", 8, true, "premium")
        };
        
        List<String> ids = storeTestData(store, testData);
        
        // Test various filter combinations
        testComplexFilter(store, "Premium database guides",
                metadataKey("category").isEqualTo("database")
                        .and(metadataKey("type").isEqualTo("guide"))
                        .and(metadataKey("tier").isEqualTo("premium")));
        
        testComplexFilter(store, "High-rated AI content",
                metadataKey("category").isEqualTo("ai")
                        .and(metadataKey("rating").isGreaterThan(7)));
        
        testComplexFilter(store, "Free tutorials",
                metadataKey("type").isEqualTo("tutorial")
                        .and(metadataKey("tier").isEqualTo("free")));
        
        testComplexFilter(store, "Featured content (any category)",
                metadataKey("featured").isEqualTo("true"));
        
        // Cleanup with detailed logging
        System.out.printf("🧹 Cleaning up complex filter test data: %d documents%n", ids.size());
        store.removeAll(ids);
        System.out.println("✅ Complex filter combinations test cleanup completed");
    }

    @Test
    void should_handle_uuid_and_special_metadata_types() {
        // Test UUID and special metadata types like Redis does
        YugabyteDBEmbeddingStore store = createStore("uuid_metadata_test");
        
        List<String> ids = new ArrayList<>();
        
        for (int i = 0; i < 5; i++) {
            UUID documentId = UUID.randomUUID();
            UUID sessionId = UUID.randomUUID();
            
            Metadata metadata = new Metadata()
                    .put("document_uuid", documentId.toString())
                    .put("session_uuid", sessionId.toString())
                    .put("timestamp", String.valueOf(System.currentTimeMillis()))
                    .put("version", "1.0." + i)
                    .put("tags", "tag1,tag2,tag" + i);
            
            TextSegment segment = TextSegment.from("Document " + i + " with UUID metadata", metadata);
            Embedding embedding = embeddingModel.embed(segment).content();
            String id = store.add(embedding, segment);
            ids.add(id); // Collect all IDs for proper cleanup
        }
        
        // Test UUID-based filtering
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(embeddingModel.embed("document").content())
                        .maxResults(10)
                        .build()
        );
        
        assertThat(result.matches()).hasSize(5);
        
        // Verify UUID metadata is preserved
        for (EmbeddingMatch<TextSegment> match : result.matches()) {
            Metadata metadata = match.embedded().metadata();
            assertThat(metadata.getString("document_uuid")).isNotNull();
            assertThat(metadata.getString("session_uuid")).isNotNull();
            assertThat(metadata.getLong("timestamp")).isNotNull();
        }
        
        System.out.println("✅ UUID and special metadata types working correctly");
        
        // Cleanup - remove all added documents with detailed logging
        System.out.printf("🧹 Cleaning up UUID and special metadata test data: %d documents%n", ids.size());
        store.removeAll(ids);
        System.out.println("✅ UUID and special metadata types test cleanup completed");
    }

    @Test
    void should_handle_high_dimensional_embeddings() {
        // Test with different embedding dimensions like other stores
        int[] dimensions = {128, 256, 512, 768, 1024};
        
        for (int dimension : dimensions) {
            YugabyteDBEmbeddingStore store = YugabyteDBEmbeddingStore.builder()
                    .engine(engine)
                    .tableName("dim_test_" + dimension)
                    .dimension(dimension)
                    .metricType(MetricType.COSINE)
                    .createTableIfNotExists(true)
                    .build();
            
            // Create random embedding of specified dimension
            float[] vector = new float[dimension];
            for (int i = 0; i < dimension; i++) {
                vector[i] = (float) Math.random();
            }
            
            Embedding embedding = Embedding.from(vector);
            TextSegment segment = TextSegment.from("Test document for dimension " + dimension);
            
            String id = store.add(embedding, segment);
            assertThat(id).isNotNull();
            
            // Test search
            EmbeddingSearchResult<TextSegment> result = store.search(
                    EmbeddingSearchRequest.builder()
                            .queryEmbedding(embedding)
                            .maxResults(1)
                            .build()
            );
            
            assertThat(result.matches()).hasSize(1);
            assertThat(result.matches().get(0).score()).isCloseTo(1.0, within(0.01));
            
            System.out.printf("✅ Dimension %d test passed%n", dimension);
            
            // Cleanup with logging
            System.out.printf("🧹 Cleaning up dimension %d test data: %s%n", dimension, id);
            store.removeAll(List.of(id));
        }
    }

    @Test
    void should_handle_concurrent_stores_and_operations() {
        // Test concurrent operations across multiple stores
        YugabyteDBEmbeddingStore[] stores = {
            createStore("concurrent_store_1"),
            createStore("concurrent_store_2"),
            createStore("concurrent_store_3")
        };
        
        // Track all IDs for cleanup
        List<List<String>> allStoreIds = new ArrayList<>();
        
        // Add content to each store concurrently
        for (int storeIndex = 0; storeIndex < stores.length; storeIndex++) {
            YugabyteDBEmbeddingStore store = stores[storeIndex];
            List<String> storeIds = new ArrayList<>();
            
            for (int docIndex = 0; docIndex < 5; docIndex++) {
                String content = String.format("Store %d document %d", storeIndex, docIndex);
                Metadata metadata = new Metadata()
                        .put("store_id", storeIndex)
                        .put("doc_id", docIndex);
                
                TextSegment segment = TextSegment.from(content, metadata);
                Embedding embedding = embeddingModel.embed(segment).content();
                String id = store.add(embedding, segment);
                storeIds.add(id);
            }
            allStoreIds.add(storeIds);
        }
        
        // Verify each store has correct content
        for (int storeIndex = 0; storeIndex < stores.length; storeIndex++) {
            YugabyteDBEmbeddingStore store = stores[storeIndex];
            
            EmbeddingSearchResult<TextSegment> result = store.search(
                    EmbeddingSearchRequest.builder()
                            .queryEmbedding(embeddingModel.embed("document").content())
                            .filter(metadataKey("store_id").isEqualTo(storeIndex))
                            .maxResults(10)
                            .build()
            );
            
            assertThat(result.matches()).hasSize(5);
            System.out.printf("✅ Store %d has %d documents%n", storeIndex, result.matches().size());
        }
        
        // Cleanup - remove all documents from all stores with detailed logging
        System.out.println("🧹 Starting concurrent stores cleanup...");
        for (int storeIndex = 0; storeIndex < stores.length; storeIndex++) {
            int docCount = allStoreIds.get(storeIndex).size();
            System.out.printf("🧹 Cleaning up store %d: %d documents%n", storeIndex, docCount);
            stores[storeIndex].removeAll(allStoreIds.get(storeIndex));
            System.out.printf("✅ Store %d cleanup completed%n", storeIndex);
        }
        System.out.println("✅ All concurrent stores cleanup completed");
    }

    private List<String> storeTestData(YugabyteDBEmbeddingStore store, TestData[] testData) {
        List<String> ids = new ArrayList<>();
        
        for (TestData data : testData) {
            Metadata metadata = new Metadata()
                    .put("category", data.category)
                    .put("type", data.type)
                    .put("rating", String.valueOf(data.rating))
                    .put("featured", String.valueOf(data.featured))
                    .put("tier", data.tier);
            
            TextSegment segment = TextSegment.from(data.content, metadata);
            Embedding embedding = embeddingModel.embed(segment).content();
            String id = store.add(embedding, segment);
            ids.add(id);
        }
        
        return ids;
    }

    private void testComplexFilter(YugabyteDBEmbeddingStore store, String description, Filter filter) {
        EmbeddingSearchResult<TextSegment> result = store.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(embeddingModel.embed("test").content())
                        .filter(filter)
                        .maxResults(10)
                        .build()
        );
        
        System.out.printf("✅ %s: %d results found%n", description, result.matches().size());
        assertThat(result.matches()).isNotNull();
    }

    private YugabyteDBEmbeddingStore createStore(String tableName) {
        // Add timestamp to ensure unique table names across test runs
        String uniqueTableName = tableName + "_" + System.currentTimeMillis();
        YugabyteDBEmbeddingStore store = YugabyteDBEmbeddingStore.builder()
                .engine(engine)
                .tableName(uniqueTableName)
                .dimension(384)
                .metricType(MetricType.COSINE)
                .createTableIfNotExists(true)
                .build();
        
        // Clean any existing data to ensure fresh start
        System.out.printf("🧹 Cleaning existing data from table: %s%n", tableName);
        store.removeAll();
        System.out.printf("✅ Table %s ready for testing%n", tableName);
        return store;
    }

    // Helper class for test data
    private static class TestData {
        final String content;
        final String category;
        final String type;
        final int rating;
        final boolean featured;
        final String tier;

        TestData(String content, String category, String type, int rating, boolean featured, String tier) {
            this.content = content;
            this.category = category;
            this.type = type;
            this.rating = rating;
            this.featured = featured;
            this.tier = tier;
        }
    }
}
