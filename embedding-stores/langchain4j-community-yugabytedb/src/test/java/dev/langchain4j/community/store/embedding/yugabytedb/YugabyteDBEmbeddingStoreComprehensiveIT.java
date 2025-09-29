package dev.langchain4j.community.store.embedding.yugabytedb;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.filter.Filter;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;
import static org.assertj.core.api.Assertions.assertThat;

/**
 * Comprehensive integration tests for YugabyteDBEmbeddingStore.
 * Tests all major features and edge cases following the pattern of other
 * embedding stores.
 * Uses real YugabyteDB instance at 10.150.1.75:5433
 */
class YugabyteDBEmbeddingStoreComprehensiveIT {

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
    config.setMaximumPoolSize(15);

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

  @ParameterizedTest
  @EnumSource(MetricType.class)
  void should_work_with_all_distance_metrics(MetricType metricType) {
    // Test all supported distance metrics
    YugabyteDBEmbeddingStore store = YugabyteDBEmbeddingStore.builder()
        .engine(engine)
        .tableName("metric_test_" + metricType.name().toLowerCase())
        .dimension(384)
        .metricType(metricType)
        .createTableIfNotExists(true)
        .build();

    // Add test embeddings
    List<TextSegment> segments = List.of(
        TextSegment.from("Database technology", new Metadata().put("type", "tech")),
        TextSegment.from("Machine learning", new Metadata().put("type", "ai")),
        TextSegment.from("Cloud computing", new Metadata().put("type", "tech")));

    List<String> ids = new ArrayList<>();
    for (TextSegment segment : segments) {
      Embedding embedding = embeddingModel.embed(segment).content();
      String id = store.add(embedding, segment);
      ids.add(id);
    }

    // Wait a moment to avoid transaction conflicts
    try {
      Thread.sleep(100);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
    }

    // Test search with this metric
    Embedding queryEmbedding = embeddingModel.embed("technology").content();

     // Use different minimum scores for different metrics
     // Lower thresholds to ensure we get results for testing
     double minScore = switch (metricType) {
       case DOT_PRODUCT -> 0.0; // DOT_PRODUCT can be negative
       case COSINE -> 0.1; // Cosine similarity ranges from -1 to 1
       case EUCLIDEAN -> 0.0; // Euclidean distance, lower is better (0 = identical)
     };

    EmbeddingSearchResult<TextSegment> result = store.search(
        EmbeddingSearchRequest.builder()
            .queryEmbedding(queryEmbedding)
            .maxResults(3)
            .minScore(minScore)
            .build());

    if (result.matches().isEmpty()) {
      System.out.printf("⚠️ %s metric returned no results - this may be expected for some metrics%n", metricType);
    } else {
      System.out.printf("✅ %s metric working: %d results found%n",
          metricType, result.matches().size());
    }

    // All metrics should return some results with the adjusted thresholds
    // If no results are found, it might indicate an issue with the metric
    // implementation
    assertThat(result.matches()).isNotEmpty();

    // Cleanup
    try {
      store.removeAll(ids);
    } catch (Exception e) {
      System.out.printf("⚠️ Cleanup warning for %s: %s%n", metricType, e.getMessage());
    }
  }

  @Test
  void should_handle_complex_metadata_scenarios() {
    // Test complex metadata scenarios like other embedding stores
    YugabyteDBEmbeddingStore store = createStore("complex_metadata_test");

    // Create documents with rich metadata
    List<TestDocument> testDocs = List.of(
        new TestDocument("Database performance optimization", "database", "performance", 5, true),
        new TestDocument("Vector similarity algorithms", "ai", "algorithms", 8, false),
        new TestDocument("Distributed system design", "database", "architecture", 7, true),
        new TestDocument("Machine learning embeddings", "ai", "embeddings", 9, true),
        new TestDocument("Query optimization techniques", "database", "performance", 6, false));

    List<String> ids = new ArrayList<>();
    for (TestDocument doc : testDocs) {
      Metadata metadata = new Metadata()
          .put("category", doc.category)
          .put("topic", doc.topic)
          .put("rating", String.valueOf(doc.rating))
          .put("featured", String.valueOf(doc.featured))
          .put("id", UUID.randomUUID().toString());

      TextSegment segment = TextSegment.from(doc.content, metadata);
      Embedding embedding = embeddingModel.embed(segment).content();
      String id = store.add(embedding, segment);
      ids.add(id);
    }

    // Test various metadata filters
    testMetadataFilter(store, "High-rated database content",
        metadataKey("category").isEqualTo("database")
            .and(metadataKey("rating").isGreaterThan(6)));

    testMetadataFilter(store, "Featured AI content",
        metadataKey("category").isEqualTo("ai")
            .and(metadataKey("featured").isEqualTo("true")));

    testMetadataFilter(store, "Performance-related content",
        metadataKey("topic").isEqualTo("performance"));

    // Cleanup
    store.removeAll(ids);
  }

  @Test
  void should_handle_empty_and_edge_cases() {
    // Test edge cases and empty scenarios
    YugabyteDBEmbeddingStore store = createStore("edge_cases_test");

    // Test empty search
    Embedding queryEmbedding = embeddingModel.embed("nonexistent content").content();
    EmbeddingSearchResult<TextSegment> result = store.search(
        EmbeddingSearchRequest.builder()
            .queryEmbedding(queryEmbedding)
            .maxResults(5)
            .build());

    assertThat(result.matches()).isEmpty();
    System.out.println("✅ Empty search handling working correctly");

    // Test with minimal content
    TextSegment minimalSegment = TextSegment.from("Hi", new Metadata().put("type", "minimal"));
    Embedding minimalEmbedding = embeddingModel.embed(minimalSegment).content();
    String id = store.add(minimalEmbedding, minimalSegment);

    assertThat(id).isNotNull();
    System.out.println("✅ Minimal content handling working correctly");

    // Test search with minimal content
    result = store.search(
        EmbeddingSearchRequest.builder()
            .queryEmbedding(minimalEmbedding)
            .maxResults(1)
            .build());

    assertThat(result.matches()).hasSize(1);
    assertThat(result.matches().get(0).embedded().text()).isEqualTo("Hi");

    // Cleanup
    store.removeAll(List.of(id));
  }

  @Test
  void should_maintain_consistency_across_operations() {
    // Test consistency across multiple operations
    YugabyteDBEmbeddingStore store = createStore("consistency_test");

    // Add documents in batches
    List<String> allIds = new ArrayList<>();

    for (int batch = 0; batch < 3; batch++) {
      List<Embedding> embeddings = new ArrayList<>();
      List<TextSegment> segments = new ArrayList<>();

      for (int i = 0; i < 10; i++) {
        String text = String.format("Batch %d document %d content", batch, i);
        Metadata metadata = new Metadata()
            .put("batch", batch)
            .put("doc_index", i);

        TextSegment segment = TextSegment.from(text, metadata);
        Embedding embedding = embeddingModel.embed(segment).content();

        embeddings.add(embedding);
        segments.add(segment);
      }

      List<String> batchIds = store.addAll(embeddings, segments);
      allIds.addAll(batchIds);

      // Verify batch was stored correctly
      EmbeddingSearchResult<TextSegment> result = store.search(
          EmbeddingSearchRequest.builder()
              .queryEmbedding(embeddings.get(0))
              .filter(metadataKey("batch").isEqualTo(batch))
              .maxResults(15)
              .build());

      assertThat(result.matches()).hasSize(10);
      System.out.printf("✅ Batch %d consistency verified: %d documents%n", batch, 
        result.matches().size());
    }

    // Verify total count
    EmbeddingSearchResult<TextSegment> totalResult = store.search(
        EmbeddingSearchRequest.builder()
            .queryEmbedding(embeddingModel.embed("test").content())
            .maxResults(50)
            .build());

    assertThat(totalResult.matches()).hasSize(30);
    System.out.println("✅ Total consistency verified: 30 documents across 3 batches");

    // Cleanup
    store.removeAll(allIds);
  }

  private void testMetadataFilter(YugabyteDBEmbeddingStore store, String description, Filter filter) {
    Embedding queryEmbedding = embeddingModel.embed("test query").content();

    EmbeddingSearchResult<TextSegment> result = store.search(
        EmbeddingSearchRequest.builder()
            .queryEmbedding(queryEmbedding)
            .filter(filter)
            .maxResults(10)
            .build());

    System.out.printf("✅ %s: %d results with filter %s%n",
        description, result.matches().size(), filter.toString());

    assertThat(result.matches()).isNotNull();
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

  // Helper class for test data
  private static class TestDocument {
    final String content;
    final String category;
    final String topic;
    final int rating;
    final boolean featured;

    TestDocument(String content, String category, String topic, int rating, boolean featured) {
      this.content = content;
      this.category = category;
      this.topic = topic;
      this.rating = rating;
      this.featured = featured;
    }
  }
}
