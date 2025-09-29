package dev.langchain4j.community.store.embedding.yugabytedb;

import dev.langchain4j.store.embedding.EmbeddingStoreWithRemovalIT;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;

import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;

/**
 * Integration tests for YugabyteDBEmbeddingStore removal operations.
 */
@Testcontainers
class YugabyteDBEmbeddingStoreRemovalIT extends EmbeddingStoreWithRemovalIT {

    @Container
    @SuppressWarnings("resource")
    static final PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("pgvector/pgvector:pg16")
            .withDatabaseName("test")
            .withUsername("test")
            .withPassword("test")
            .withCommand("postgres", "-c", "shared_preload_libraries=vector");

    static YugabyteDBEngine engine;
    static HikariDataSource dataSource;

    @BeforeAll
    static void setup() {
        postgres.start();
        
        HikariConfig config = new HikariConfig();
        config.setJdbcUrl(postgres.getJdbcUrl());
        config.setUsername(postgres.getUsername());
        config.setPassword(postgres.getPassword());
        config.setDriverClassName("org.postgresql.Driver");
        config.setMaximumPoolSize(5);
        
        dataSource = new HikariDataSource(config);
        engine = YugabyteDBEngine.from(dataSource);
    }

    @AfterAll
    static void cleanup() {
        if (engine != null) {
            engine.close();
        }
        if (dataSource != null) {
            dataSource.close();
        }
        postgres.stop();
    }

    @Override
    protected YugabyteDBEmbeddingStore embeddingStore() {
        return YugabyteDBEmbeddingStore.builder()
                .engine(engine)
                .tableName("test_removal_embeddings")
                .dimension(384) // Dimension for all-MiniLM-L6-v2
                .metricType(MetricType.COSINE)
                .createTableIfNotExists(true)
                .build();
    }

    
    @Override
    protected dev.langchain4j.model.embedding.EmbeddingModel embeddingModel() {
        return new dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel();
    }
}
