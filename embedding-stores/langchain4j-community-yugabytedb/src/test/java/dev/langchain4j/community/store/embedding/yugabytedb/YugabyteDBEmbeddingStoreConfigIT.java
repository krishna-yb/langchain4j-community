package dev.langchain4j.community.store.embedding.yugabytedb;

import static dev.langchain4j.store.embedding.TestUtils.awaitUntilAsserted;
import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;
import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreWithFilteringIT;
import dev.langchain4j.store.embedding.filter.Filter;

import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;

import java.sql.SQLException;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/**
 * Configuration-based integration tests for YugabyteDBEmbeddingStore.
 * Tests all three metadata storage modes and SQL injection prevention.
 * 
 * Uses existing YugabyteDB instance at 10.150.1.75:5433
 */
abstract class YugabyteDBEmbeddingStoreConfigIT extends EmbeddingStoreWithFilteringIT {

    static YugabyteDBEmbeddingStore embeddingStore;
    static YugabyteDBEngine engine;
    static HikariDataSource dataSource;

    EmbeddingModel embeddingModel = new AllMiniLmL6V2QuantizedEmbeddingModel();

    static String TABLE_NAME = "test_config"; // Will be overridden by each test class
    static final int TABLE_DIMENSION = 384;
    
    // YugabyteDB connection details (can be overridden via system properties)
    static final String YUGABYTE_HOST = System.getProperty("yugabytedb.host", "10.150.1.75");
    static final int YUGABYTE_PORT = Integer.parseInt(System.getProperty("yugabytedb.port", "5433"));
    static final String YUGABYTE_DATABASE = System.getProperty("yugabytedb.database", "yugabyte");
    static final String YUGABYTE_USERNAME = System.getProperty("yugabytedb.username", "yugabyte");
    static final String YUGABYTE_PASSWORD = System.getProperty("yugabytedb.password", "yugabyte");

    /**
     * Configures the embedding store with the specified metadata storage configuration.
     * This method sets up the database connection and creates the store instance.
     */
    static void configureStore(String tableName, MetadataStorageConfig config) {
        // Setup database connection if not already done
        if (engine == null) {
            HikariConfig hikariConfig = new HikariConfig();
            hikariConfig.setJdbcUrl(String.format("jdbc:postgresql://%s:%d/%s", 
                    YUGABYTE_HOST, YUGABYTE_PORT, YUGABYTE_DATABASE));
            hikariConfig.setUsername(YUGABYTE_USERNAME);
            hikariConfig.setPassword(YUGABYTE_PASSWORD);
            hikariConfig.setDriverClassName("org.postgresql.Driver");
            hikariConfig.setMaximumPoolSize(5);
            
            dataSource = new HikariDataSource(hikariConfig);
            engine = YugabyteDBEngine.from(dataSource);
        }

        // Set the table name for this test class
        TABLE_NAME = tableName;
        
        // Create embedding store with the specified configuration
        embeddingStore = YugabyteDBEmbeddingStore.builder()
                .engine(engine)
                .tableName(TABLE_NAME)
                .dimension(TABLE_DIMENSION)
                .metricType(MetricType.COSINE)
                .createTableIfNotExists(true)
                .metadataStorageConfig(config)
                .build();
    }

    @AfterAll
    static void cleanup() {
        if (engine != null) {
            engine.close();
        }
        if (dataSource != null) {
            dataSource.close();
        }
        // Note: We don't stop the YugabyteDB instance as it's externally managed
    }

    @BeforeEach
    void setupTable() {
        try (var connection = engine.getConnection()) {
            // Drop and recreate table to ensure correct schema
            try {
                connection.createStatement().executeUpdate("DROP TABLE IF EXISTS " + TABLE_NAME + " CASCADE");
            } catch (SQLException e) {
                // Ignore if table doesn't exist
            }
            // Recreate table with current schema
            embeddingStore.createTableIfNotExists();
        } catch (SQLException e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    protected void ensureStoreIsEmpty() {
        // it's not necessary to clear the store before every test
    }

    @Override
    protected EmbeddingStore<TextSegment> embeddingStore() {
        return embeddingStore;
    }

    @Override
    protected EmbeddingModel embeddingModel() {
        return embeddingModel;
    }

    @Override
    protected boolean supportsContains() {
        return true;
    }

    /**
     * Tests comprehensive SQL injection prevention across all metadata storage modes.
     * Ensures that malicious SQL in filter values cannot compromise the database.
     * Tests multiple attack vectors and verifies data integrity.
     */
    @Test
    void sqlInjectionShouldBePrevented() {
        // Setup test data with multiple embeddings and metadata
        List<TextSegment> testSegments = Arrays.asList(
            TextSegment.from("secure document 1", Metadata.from("category", "public").put("priority", 1)),
            TextSegment.from("secure document 2", Metadata.from("category", "private").put("priority", 2)),
            TextSegment.from("secure document 3", Metadata.from("category", "confidential").put("priority", 3))
        );
        
        List<Embedding> testEmbeddings = testSegments.stream()
                .map(segment -> embeddingModel().embed(segment.text()).content())
                .collect(java.util.stream.Collectors.toList());
        
        // Add all test documents
        embeddingStore().addAll(testEmbeddings, testSegments);
        awaitUntilAsserted(() -> assertThat(getAllEmbeddings()).hasSize(3));
        
        // Test various SQL injection attack vectors
        List<String> maliciousInputs = Arrays.asList(
            // Classic SQL injection attempts
            "'; DROP TABLE " + TABLE_NAME + "; --",
            "' OR '1'='1",
            "'; DELETE FROM " + TABLE_NAME + "; --",
            "' UNION SELECT * FROM information_schema.tables; --",
            
            // Advanced injection attempts
            "'; INSERT INTO " + TABLE_NAME + " VALUES ('malicious'); --",
            "' OR 1=1; UPDATE " + TABLE_NAME + " SET content='hacked'; --",
            "'; CREATE TABLE hacked_table (id INT); --",
            
            // Encoded injection attempts
            "%27%3B%20DROP%20TABLE%20" + TABLE_NAME + "%3B%20--",
            "\\'; DROP TABLE " + TABLE_NAME + "; --"
        );
        
        Embedding queryEmbedding = embeddingModel().embed("test query").content();
        
        // Test each malicious input
        for (String maliciousInput : maliciousInputs) {
            System.out.printf("🛡️ Testing SQL injection prevention with: %s%n", 
                    maliciousInput.length() > 50 ? maliciousInput.substring(0, 50) + "..." : maliciousInput);
            
            Filter maliciousFilter = metadataKey("category").isEqualTo(maliciousInput);
            
            EmbeddingSearchRequest searchRequest = EmbeddingSearchRequest.builder()
                    .queryEmbedding(queryEmbedding)
                    .maxResults(10)
                    .filter(maliciousFilter)
                    .build();
            
            try {
                // Execute search with malicious filter
                var results = embeddingStore().search(searchRequest);
                // Should return empty results (no matches) but not crash
                assertThat(results.matches()).isEmpty();
            } catch (Exception e) {
                // Some malicious inputs might cause exceptions, which is acceptable
                // as long as they don't compromise the database
                System.out.printf("Exception caught (expected): %s%n", e.getClass().getSimpleName());
            }
        }
        
        // Verify database integrity - all original data should still be there
        awaitUntilAsserted(() -> {
            List<EmbeddingMatch<TextSegment>> allResults = getAllEmbeddings();
            assertThat(allResults).hasSize(3);
            
            // Verify original data is intact
            Set<String> originalTexts = testSegments.stream()
                    .map(TextSegment::text)
                    .collect(java.util.stream.Collectors.toSet());
            
            Set<String> retrievedTexts = allResults.stream()
                    .map(match -> match.embedded().text())
                    .collect(java.util.stream.Collectors.toSet());
            
            assertThat(retrievedTexts).containsExactlyInAnyOrderElementsOf(originalTexts);
        });
        
        // Test that legitimate queries still work after injection attempts
        Filter legitimateFilter = metadataKey("category").isEqualTo("public");
        EmbeddingSearchRequest legitimateRequest = EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(10)
                .filter(legitimateFilter)
                .build();
        
        var legitimateResults = embeddingStore().search(legitimateRequest);
        assertThat(legitimateResults.matches()).hasSize(1);
        assertThat(legitimateResults.matches().get(0).embedded().text()).isEqualTo("secure document 1");
        
        System.out.println("✅ SQL injection prevention test completed successfully");
    }

    /**
     * Tests that the configured metadata storage mode works correctly.
     * This is an abstract method that each concrete test class should implement
     * to verify their specific storage mode behavior.
     */
    @Test
    abstract void testMetadataStorageMode();

    /**
     * Tests embedding search with metadata filtering for the configured storage mode.
     */
    @Test
    abstract void testSearchWithMetadataFilter();

    /**
     * Custom test for column-per-key metadata storage with proper await logic.
     * Tests that metadata is correctly stored and retrieved from individual columns.
     */
    @Test
    public void should_add_embedding_with_segment_with_column_metadata() {
        EmbeddingStore<TextSegment> store = embeddingStore();
        EmbeddingModel model = embeddingModel();

        TextSegment segment = TextSegment.from("test", Metadata.from("key", "value"));
        Embedding embedding = model.embed(segment.text()).content();

        store.add(embedding, segment);

        awaitUntilAsserted(() -> {
            EmbeddingSearchRequest searchRequest = EmbeddingSearchRequest.builder()
                    .queryEmbedding(embedding)
                    .maxResults(1)
                    .build();
            List<EmbeddingMatch<TextSegment>> relevant = store.search(searchRequest).matches();
            assertThat(relevant).hasSize(1);
            assertThat(relevant.get(0).embedded().text()).isEqualTo("test");
            assertThat(relevant.get(0).embedded().metadata().getString("key")).isEqualTo("value");
        });
    }

    /**
     * Concrete test class for COLUMN_PER_KEY metadata storage mode.
     */
    static class ColumnPerKeyConfigIT extends YugabyteDBEmbeddingStoreConfigIT {

        static {
            MetadataStorageConfig config = DefaultMetadataStorageConfig.columnPerKey(
                    Arrays.asList(
                            // Original test columns
                            "user_id UUID",
                            "category TEXT",
                            "priority INTEGER",
                            "age DOUBLE PRECISION",
                            "key TEXT",
                            "name TEXT",
                            "city TEXT",
                            "country TEXT",
                            "found_in TEXT",
                            // Parent class test columns
                            "integer_max INTEGER",
                            "integer_min INTEGER",
                            "integer_0 INTEGER",
                            "integer_1 INTEGER",
                            "integer_minus_1 INTEGER",
                            "float_max REAL",
                            "float_min REAL",
                            "float_0 REAL",
                            "float_1 REAL",
                            "float_minus_1 REAL",
                            "float_123 REAL",
                            "double_0 DOUBLE PRECISION",
                            "double_1 DOUBLE PRECISION",
                            "double_minus_1 DOUBLE PRECISION",
                            "double_123 DOUBLE PRECISION",
                            "long_max BIGINT",
                            "long_min BIGINT",
                            "long_0 BIGINT",
                            "long_1 BIGINT",
                            "long_minus_1 BIGINT",
                            "long_1746714878034235396 BIGINT",
                            "string_abc TEXT",
                            "string_empty TEXT",
                            "string_space TEXT",
                            "uuid UUID"
                    )
            );
            configureStore("test_config_column", config);
        }

        @Override
        @Test
        void testMetadataStorageMode() {
            // Test that column-based metadata works
            Metadata metadata = new Metadata();
            metadata.put("user_id", "123e4567-e89b-12d3-a456-426614174000");
            metadata.put("category", "important");
            metadata.put("priority", 1);
            TextSegment segment = TextSegment.from("test content", metadata);

            Embedding embedding = embeddingModel().embed(segment.text()).content();
            embeddingStore().add(embedding, segment);

            awaitUntilAsserted(() -> {
                var results = embeddingStore().search(EmbeddingSearchRequest.builder()
                        .queryEmbedding(embedding)
                        .maxResults(1)
                        .build());
                assertThat(results.matches()).hasSize(1);
                assertThat(results.matches().get(0).embedded().metadata().getString("category"))
                        .isEqualTo("important");
            });
        }

        @Override
        @Test
        void testSearchWithMetadataFilter() {
            // Add embeddings with different metadata
            Metadata metadata1 = new Metadata();
            metadata1.put("category", "work");
            metadata1.put("priority", 1);
            TextSegment segment1 = TextSegment.from("content 1", metadata1);
            
            Metadata metadata2 = new Metadata();
            metadata2.put("category", "personal");
            metadata2.put("priority", 2);
            TextSegment segment2 = TextSegment.from("content 2", metadata2);

            Embedding embedding1 = embeddingModel().embed(segment1.text()).content();
            Embedding embedding2 = embeddingModel().embed(segment2.text()).content();

            embeddingStore().add(embedding1, segment1);
            embeddingStore().add(embedding2, segment2);

            // Search with category filter
            Filter filter = metadataKey("category").isEqualTo("work");
            var results = embeddingStore().search(EmbeddingSearchRequest.builder()
                    .queryEmbedding(embedding1)
                    .maxResults(10)
                    .filter(filter)
                    .build());

            assertThat(results.matches()).hasSize(1);
            assertThat(results.matches().get(0).embedded().metadata().getString("category"))
                    .isEqualTo("work");
        }
    }

    /**
     * Concrete test class for COMBINED_JSON metadata storage mode.
     */
    static class CombinedJsonConfigIT extends YugabyteDBEmbeddingStoreConfigIT {

        static {
            MetadataStorageConfig config = DefaultMetadataStorageConfig.combinedJson();
            configureStore("test_config_json", config);
        }

        @Override
        @Test
        void testMetadataStorageMode() {
            // Test that JSON metadata works
            Metadata metadata = new Metadata();
            metadata.put("user_id", "user123");
            metadata.put("tags", Arrays.asList("tag1", "tag2").toString());
            metadata.put("score", 95.5);
            TextSegment segment = TextSegment.from("test content", metadata);

            Embedding embedding = embeddingModel().embed(segment.text()).content();
            embeddingStore().add(embedding, segment);

            awaitUntilAsserted(() -> {
                var results = embeddingStore().search(EmbeddingSearchRequest.builder()
                        .queryEmbedding(embedding)
                        .maxResults(1)
                        .build());
                assertThat(results.matches()).hasSize(1);
                assertThat(results.matches().get(0).embedded().metadata().getString("user_id"))
                        .isEqualTo("user123");
            });
        }

        @Override
        @Test
        void testSearchWithMetadataFilter() {
            // Add embeddings with different metadata
            Metadata metadata1 = new Metadata();
            metadata1.put("type", "document");
            metadata1.put("status", "published");
            TextSegment segment1 = TextSegment.from("content 1", metadata1);
            
            Metadata metadata2 = new Metadata();
            metadata2.put("type", "image");
            metadata2.put("status", "draft");
            TextSegment segment2 = TextSegment.from("content 2", metadata2);

            Embedding embedding1 = embeddingModel().embed(segment1.text()).content();
            Embedding embedding2 = embeddingModel().embed(segment2.text()).content();

            embeddingStore().add(embedding1, segment1);
            embeddingStore().add(embedding2, segment2);

            // Search with type filter
            Filter filter = metadataKey("type").isEqualTo("document");
            var results = embeddingStore().search(EmbeddingSearchRequest.builder()
                    .queryEmbedding(embedding1)
                    .maxResults(10)
                    .filter(filter)
                    .build());

            assertThat(results.matches()).hasSize(1);
            assertThat(results.matches().get(0).embedded().metadata().getString("type"))
                    .isEqualTo("document");
        }
    }

    /**
     * Concrete test class for COMBINED_JSONB metadata storage mode.
     */
    static class CombinedJsonbConfigIT extends YugabyteDBEmbeddingStoreConfigIT {

        static {
            MetadataStorageConfig config = DefaultMetadataStorageConfig.combinedJsonb();
            configureStore("test_config_jsonb", config);
        }

        @Override
        @Test
        void testMetadataStorageMode() {
            // Test that JSONB metadata works with complex data
            Metadata metadata = new Metadata();
            metadata.put("user_id", "user123");
            metadata.put("nested", "complex_value");
            metadata.put("number", 42);
            metadata.put("boolean", "true");
            TextSegment segment = TextSegment.from("test content", metadata);

            Embedding embedding = embeddingModel().embed(segment.text()).content();
            embeddingStore().add(embedding, segment);

            awaitUntilAsserted(() -> {
                var results = embeddingStore().search(EmbeddingSearchRequest.builder()
                        .queryEmbedding(embedding)
                        .maxResults(1)
                        .build());
                assertThat(results.matches()).hasSize(1);
                assertThat(results.matches().get(0).embedded().metadata().getString("user_id"))
                        .isEqualTo("user123");
                assertThat(results.matches().get(0).embedded().metadata().getInteger("number"))
                        .isEqualTo(42);
            });
        }

        @Override
        @Test
        void testSearchWithMetadataFilter() {
            // Add embeddings with different metadata
            Metadata metadata1 = new Metadata();
            metadata1.put("department", "engineering");
            metadata1.put("level", "senior");
            TextSegment segment1 = TextSegment.from("content 1", metadata1);
            
            Metadata metadata2 = new Metadata();
            metadata2.put("department", "marketing");
            metadata2.put("level", "junior");
            TextSegment segment2 = TextSegment.from("content 2", metadata2);

            Embedding embedding1 = embeddingModel().embed(segment1.text()).content();
            Embedding embedding2 = embeddingModel().embed(segment2.text()).content();

            embeddingStore().add(embedding1, segment1);
            embeddingStore().add(embedding2, segment2);

            // Search with department filter
            Filter filter = metadataKey("department").isEqualTo("engineering");
            var results = embeddingStore().search(EmbeddingSearchRequest.builder()
                    .queryEmbedding(embedding1)
                    .maxResults(10)
                    .filter(filter)
                    .build());

            assertThat(results.matches()).hasSize(1);
            assertThat(results.matches().get(0).embedded().metadata().getString("department"))
                    .isEqualTo("engineering");
        }
    }
}
