package dev.langchain4j.community.store.embedding.yugabytedb;

import static dev.langchain4j.internal.Utils.isNotNullOrBlank;
import static dev.langchain4j.internal.Utils.randomUUID;
import static java.util.Collections.singletonList;
import static java.util.stream.Collectors.toList;

import com.pgvector.PGvector;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.RelevanceScore;
import dev.langchain4j.store.embedding.filter.Filter;
import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;

/**
 * YugabyteDB EmbeddingStore Implementation
 * YugabyteDB is a distributed SQL database that supports PostgreSQL-compatible
 * APIs.
 * This implementation leverages the pgvector extension for vector similarity
 * search.
 * Instances of this store are created by configuring a builder:
 * EmbeddingStore<TextSegment> store = YugabyteDBEmbeddingStore.builder()
 * .engine(yugabyteDBEngine)
 * .schema(schema)
 * .build();}
 */
public class YugabyteDBEmbeddingStore implements EmbeddingStore<TextSegment> {

  private final YugabyteDBEngine engine;
  private final YugabyteDBSchema schema;
  private final MetadataHandler metadataHandler;

  /**
   * Constructor for YugabyteDBEmbeddingStore
   *
   * @param builder builder.
   */
  public YugabyteDBEmbeddingStore(Builder builder) {
    this.engine = builder.engine;
    this.schema = builder.schema;
    this.metadataHandler = MetadataHandlerFactory.create(builder.metadataStorageConfig);

    if (schema.isCreateTableIfNotExists()) {
      createTableIfNotExists();
    }
  }

  @Override
  public String add(Embedding embedding) {
    String id = randomUUID();
    add(id, embedding);
    return id;
  }

  @Override
  public void add(String id, Embedding embedding) {
    addInternal(id, embedding, null);
  }

  @Override
  public String add(Embedding embedding, TextSegment textSegment) {
    String id = randomUUID();
    add(id, embedding, textSegment);
    return id;
  }

  public void add(String id, Embedding embedding, TextSegment textSegment) {
    addInternal(id, embedding, textSegment);
  }

  @Override
  public List<String> addAll(List<Embedding> embeddings) {
    List<String> ids = embeddings.stream()
        .map(embedding -> randomUUID())
        .collect(toList());

    addAllInternal(ids, embeddings, null);
    return ids;
  }

  @Override
  public List<String> addAll(List<Embedding> embeddings, List<TextSegment> textSegments) {
    if (embeddings.size() != textSegments.size()) {
      throw new IllegalArgumentException("The list of embeddings and text segments must have the same size");
    }

    List<String> ids = embeddings.stream()
        .map(embedding -> randomUUID())
        .collect(toList());

    addAllInternal(ids, embeddings, textSegments);
    return ids;
  }

  @Override
  public void addAll(List<String> ids, List<Embedding> embeddings, List<TextSegment> textSegments) {
    if (ids.size() != embeddings.size() || embeddings.size() != textSegments.size() || textSegments.size() != ids.size()) {
      throw new IllegalArgumentException("The list of ids, embeddings and text segments must have the same size");
    }

    addAllInternal(ids, embeddings, textSegments);
  }

  @Override
  public EmbeddingSearchResult<TextSegment> search(EmbeddingSearchRequest request) {
    Embedding referenceEmbedding = request.queryEmbedding();
    int maxResults = request.maxResults();
    double minScore = request.minScore();
    Filter filter = request.filter();

    // Create dynamic search SQL that works with metadata handler
    String sql = createSearchSql();

    if (filter != null) {
      String whereClause = metadataHandler.whereClause(filter);
      sql += " WHERE " + whereClause;
    }

    sql += String.format(" ORDER BY %s %s ? LIMIT ?", schema.getEmbeddingColumn(), schema.getDistanceFunction());

    try (Connection connection = engine.getConnection();
        PreparedStatement statement = connection.prepareStatement(sql)) {

      List<Float> vectorList = referenceEmbedding.vectorAsList();
      float[] vectorArray = new float[vectorList.size()];
      for (int i = 0; i < vectorList.size(); i++) {
        vectorArray[i] = vectorList.get(i);
      }
      PGvector queryVector = new PGvector(vectorArray);
      int paramIndex = 1;
      statement.setObject(paramIndex++, queryVector);

      if (filter != null) {
        paramIndex = metadataHandler.setFilterParameters(statement, filter, paramIndex);
        statement.setObject(paramIndex++, queryVector);
        statement.setInt(paramIndex, maxResults);
      } else {
        statement.setObject(paramIndex++, queryVector);
        statement.setInt(paramIndex, maxResults);
      }

      try (ResultSet resultSet = statement.executeQuery()) {
        List<EmbeddingMatch<TextSegment>> matches = new ArrayList<>();

        while (resultSet.next()) {
          String id = resultSet.getString(schema.getIdColumn());
          String content = resultSet.getString(schema.getContentColumn());
          double distance = resultSet.getDouble("distance");

          double score = calculateScore(distance);
          if (score < minScore) {
            continue;
          }

          PGvector pgvector = (PGvector) resultSet.getObject(schema.getEmbeddingColumn());
          Embedding embedding = Embedding.from(pgvector.toArray());
          
          Metadata metadata = metadataHandler.fromResultSet(resultSet);
          TextSegment textSegment = isNotNullOrBlank(content) ? TextSegment.from(content, metadata) : null;

          matches.add(new EmbeddingMatch<>(score, id, embedding, textSegment));
        }

        return new EmbeddingSearchResult<>(matches);
      }
    } catch (SQLException e) {
      throw new YugabyteDBRequestFailedException("Failed to search embeddings", e);
    } catch (YugabyteDBRequestFailedException e) {
      throw e;
    } catch (Exception e) {
      throw new YugabyteDBRequestFailedException("Failed to search embeddings", e);
    }
  }

  @Override
  public void removeAll(Collection<String> ids) {
    if (ids == null || ids.isEmpty()) {
      return;
    }

    try (Connection connection = engine.getConnection();
        PreparedStatement statement = connection.prepareStatement(schema.getDeleteSql())) {

      for (String id : ids) {
        statement.setString(1, id);
        statement.addBatch();
      }

      statement.executeBatch();
    } catch (SQLException e) {
      throw new YugabyteDBRequestFailedException("Failed to remove embeddings", e);
    } catch (YugabyteDBRequestFailedException e) {
      throw e;
    } catch (Exception e) {
      throw new YugabyteDBRequestFailedException("Failed to remove embeddings", e);
    }
  }

  @Override
  public void removeAll(Filter filter) {
    if (filter == null) {
      return;
    }

    String whereClause = metadataHandler.whereClause(filter);
    String sql = String.format("DELETE FROM %s WHERE %s", schema.getFullTableName(), whereClause);

    try (Connection connection = engine.getConnection();
        PreparedStatement statement = connection.prepareStatement(sql)) {

      metadataHandler.setFilterParameters(statement, filter, 1);
      statement.executeUpdate();
    } catch (SQLException e) {
      throw new YugabyteDBRequestFailedException("Failed to remove embeddings by filter", e);
    } catch (YugabyteDBRequestFailedException e) {
      throw e;
    } catch (Exception e) {
      throw new YugabyteDBRequestFailedException("Failed to remove embeddings by filter", e);
    }
  }

  @Override
  public void removeAll() {
    try (Connection connection = engine.getConnection();
        Statement statement = connection.createStatement()) {
      statement.executeUpdate(schema.getDeleteAllSql());
    } catch (SQLException e) {
      throw new YugabyteDBRequestFailedException("Failed to remove all embeddings", e);
    } catch (YugabyteDBRequestFailedException e) {
      throw e;
    } catch (Exception e) {
      throw new YugabyteDBRequestFailedException("Failed to remove all embeddings", e);
    }
  }

  private void addInternal(String id, Embedding embedding, TextSegment textSegment) {
    addAllInternal(singletonList(id), singletonList(embedding),
        textSegment != null ? singletonList(textSegment) : null);
  }

  private void addAllInternal(List<String> ids, List<Embedding> embeddings, List<TextSegment> textSegments) {
    // Create dynamic INSERT SQL with metadata handler
    String insertSql = createInsertSql();

    try (Connection connection = engine.getConnection();
        PreparedStatement statement = connection.prepareStatement(insertSql)) {

      for (int i = 0; i < embeddings.size(); i++) {
        String id = ids.get(i);
        Embedding embedding = embeddings.get(i);
        TextSegment textSegment = textSegments != null ? textSegments.get(i) : null;

        int paramIndex = 1;
        statement.setObject(paramIndex++, java.util.UUID.fromString(id));
        statement.setString(paramIndex++, textSegment != null ? textSegment.text() : null);

        // Use metadata handler to set metadata parameters
        Metadata metadata = textSegment != null ? textSegment.metadata() : new Metadata();
        paramIndex = metadataHandler.setMetadata(statement, paramIndex, metadata);

        // Set embedding vector
        List<Float> embeddingList = embedding.vectorAsList();
        float[] embeddingArray = new float[embeddingList.size()];
        for (int j = 0; j < embeddingList.size(); j++) {
          embeddingArray[j] = embeddingList.get(j);
        }
        PGvector vector = new PGvector(embeddingArray);
        statement.setObject(paramIndex, vector);

        statement.addBatch();
      }

      statement.executeBatch();
    } catch (SQLException e) {
      throw new YugabyteDBRequestFailedException("Failed to add embeddings", e);
    } catch (YugabyteDBRequestFailedException e) {
      throw e;
    } catch (Exception e) {
      throw new YugabyteDBRequestFailedException("Failed to add embeddings", e);
    }
  }

  /**
   * Creates dynamic INSERT SQL that works with the metadata handler
   */
  private String createInsertSql() {
    List<String> metadataColumns = metadataHandler.columnsNames();

    // Build column names
    StringBuilder columns = new StringBuilder();
    columns.append(schema.getIdColumn()).append(", ");
    columns.append(schema.getContentColumn()).append(", ");
    for (String col : metadataColumns) {
      columns.append(col).append(", ");
    }
    columns.append(schema.getEmbeddingColumn());

    // Build placeholders
    StringBuilder placeholders = new StringBuilder();
    placeholders.append("?::uuid, ?"); // id and content
    for (int i = 0; i < metadataColumns.size(); i++) {
      placeholders.append(", ?");
    }
    placeholders.append(", ?::vector"); // embedding

    // Build update clause
    StringBuilder updateClause = new StringBuilder();
    updateClause.append(schema.getContentColumn()).append(" = EXCLUDED.").append(schema.getContentColumn())
        .append(", ");
    updateClause.append(metadataHandler.insertClause()).append(", ");
    updateClause.append(schema.getEmbeddingColumn()).append(" = EXCLUDED.").append(schema.getEmbeddingColumn());

    return String.format(
        "INSERT INTO %s (%s) VALUES (%s) " +
            "ON CONFLICT (%s) DO UPDATE SET %s",
        schema.getFullTableName(),
        columns.toString(),
        placeholders.toString(),
        schema.getIdColumn(),
        updateClause.toString());
  }

  /**
   * Creates dynamic search SQL that works with the metadata handler
   */
  private String createSearchSql() {
    List<String> metadataColumns = metadataHandler.columnsNames();

    StringBuilder columns = new StringBuilder();
    columns.append(schema.getIdColumn()).append(", ");
    columns.append(schema.getContentColumn()).append(", ");
    for (String col : metadataColumns) {
      columns.append(col).append(", ");
    }
    columns.append(schema.getEmbeddingColumn()).append(", ");
    columns.append(schema.getEmbeddingColumn()).append(" ").append(schema.getDistanceFunction())
        .append(" ? AS distance");

    return String.format("SELECT %s FROM %s", columns.toString(), schema.getFullTableName());
  }

  public void createTableIfNotExists() {
    try (Connection connection = engine.getConnection();
        Statement statement = connection.createStatement()) {

      // Ensure pgvector extension is enabled
      statement.execute("CREATE EXTENSION IF NOT EXISTS vector");

      String metadataColumns = metadataHandler.columnDefinitionsString();
      if (isNotNullOrBlank(metadataColumns)) {
        metadataColumns += ", ";
      }

      // Create table with metadata handler column definitions
      String createTableSql = String.format(
          "CREATE TABLE IF NOT EXISTS %s (" +
              "%s UUID PRIMARY KEY, " +
              "%s TEXT, " +
              "%s" +
              "%s vector(%d)" +
              ")",
          schema.getFullTableName(),
          schema.getIdColumn(),
          schema.getContentColumn(),
          metadataColumns,
          schema.getEmbeddingColumn(),
          schema.getDimension());
      statement.execute(createTableSql);

      // Create metadata indexes
      metadataHandler.createMetadataIndexes(statement, schema.getFullTableName());

      // Create vector index only if index SQL is provided (not null)
      String indexSql = schema.getCreateIndexSql();
      if (indexSql != null) {
        statement.execute(indexSql);
      }

    } catch (SQLException e) {
      throw new YugabyteDBRequestFailedException("Failed to create table", e);
    } catch (YugabyteDBRequestFailedException e) {
      throw e;
    } catch (Exception e) {
      throw new YugabyteDBRequestFailedException("Failed to create table", e);
    }
  }

  private double calculateScore(double distance) {
    switch (schema.getMetricType()) {
      case COSINE:
        return RelevanceScore.fromCosineSimilarity(1.0 - distance);
      case EUCLIDEAN:
        return RelevanceScore.fromCosineSimilarity(1.0 / (1.0 + distance));
      case DOT_PRODUCT:
        // DOT_PRODUCT returns negative distances, convert to positive similarity score
        // Higher dot product (less negative) = higher similarity
        return Math.abs(distance) + 1.0; // Convert -1 to 2.0, -0.5 to 1.5, 0 to 1.0
      default:
        return RelevanceScore.fromCosineSimilarity(1.0 - distance);
    }
  }

  public static Builder builder() {
    return new Builder();
  }

  public static class Builder {
    private YugabyteDBEngine engine;
    private YugabyteDBSchema schema;
    private MetadataStorageConfig metadataStorageConfig;

    public Builder engine(YugabyteDBEngine engine) {
      this.engine = engine;
      return this;
    }

    public Builder schema(YugabyteDBSchema schema) {
      this.schema = schema;
      return this;
    }

    public Builder metadataStorageConfig(MetadataStorageConfig metadataStorageConfig) {
      this.metadataStorageConfig = metadataStorageConfig;
      return this;
    }

    // Convenience methods for backward compatibility
    public Builder tableName(String tableName) {
      ensureSchemaBuilder().tableName(tableName);
      return this;
    }

    public Builder schemaName(String schemaName) {
      ensureSchemaBuilder().schemaName(schemaName);
      return this;
    }

    public Builder contentColumn(String contentColumn) {
      ensureSchemaBuilder().contentColumn(contentColumn);
      return this;
    }

    public Builder embeddingColumn(String embeddingColumn) {
      ensureSchemaBuilder().embeddingColumn(embeddingColumn);
      return this;
    }

    public Builder idColumn(String idColumn) {
      ensureSchemaBuilder().idColumn(idColumn);
      return this;
    }

    public Builder metadataColumn(String metadataColumn) {
      ensureSchemaBuilder().metadataColumn(metadataColumn);
      return this;
    }

    public Builder metricType(MetricType metricType) {
      ensureSchemaBuilder().metricType(metricType);
      return this;
    }

    public Builder dimension(Integer dimension) {
      ensureSchemaBuilder().dimension(dimension);
      return this;
    }

    public Builder createTableIfNotExists(boolean createTableIfNotExists) {
      ensureSchemaBuilder().createTableIfNotExists(createTableIfNotExists);
      return this;
    }

    // Legacy method for backward compatibility
    @Deprecated
    public Builder distanceStrategy(MetricType metricType) {
      return metricType(metricType);
    }

    private YugabyteDBSchema.Builder schemaBuilder;

    private YugabyteDBSchema.Builder ensureSchemaBuilder() {
      if (schemaBuilder == null) {
        schemaBuilder = YugabyteDBSchema.builder();
      }
      return schemaBuilder;
    }

    public YugabyteDBEmbeddingStore build() {
      if (engine == null) {
        throw new IllegalArgumentException("YugabyteDBEngine is required");
      }

      if (schema == null) {
        if (schemaBuilder == null) {
          throw new IllegalArgumentException("Either schema or dimension must be specified");
        }
        schema = schemaBuilder.build();
      }

      return new YugabyteDBEmbeddingStore(this);
    }
  }

}
