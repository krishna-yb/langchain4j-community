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


import java.util.List;

import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;

/**
 * Example demonstrating how to use YugabyteDB as an embedding store.
 * 
 * Prerequisites:
 * 1. YugabyteDB running locally (see docker-compose.yml)
 * 2. pgvector extension enabled
 */
public class YugabyteDBExample {

    public static void main(String[] args) {
        // Step 1: Setup YugabyteDB connection
        YugabyteDBEngine engine = createYugabyteDBEngine();
        
        // Step 2: Create embedding store
        YugabyteDBEmbeddingStore embeddingStore = YugabyteDBEmbeddingStore.builder()
                .engine(engine)
                .tableName("example_embeddings")
                .dimension(384) // AllMiniLmL6V2 embedding dimension
                .metricType(MetricType.COSINE)
                .createTableIfNotExists(true)
                .build();

        // Step 3: Initialize embedding model
        EmbeddingModel embeddingModel = new AllMiniLmL6V2QuantizedEmbeddingModel();

        // Step 4: Add some sample documents
        addSampleDocuments(embeddingStore, embeddingModel);

        // Step 5: Perform similarity search
        performSimilaritySearch(embeddingStore, embeddingModel);

        // Step 6: Search with metadata filtering
        searchWithMetadataFilter(embeddingStore, embeddingModel);

        // Cleanup
        engine.close();
        
        System.out.println("✅ YugabyteDB embedding store example completed successfully!");
    }

    private static YugabyteDBEngine createYugabyteDBEngine() {
        // Option 1: Using builder (recommended)
        return YugabyteDBEngine.builder()
                .host("localhost")
                .port(5433)
                .database("yugabyte")
                .username("yugabyte")
                .password("password") // Set your password
                .maxPoolSize(10)
                .build();

        // Option 2: Using existing DataSource
        /*
        HikariConfig config = new HikariConfig();
        config.setJdbcUrl("jdbc:yugabytedb://localhost:5433/yugabyte");
        config.setUsername("yugabyte");
        config.setPassword("password");
        config.setDriverClassName("com.yugabyte.Driver");
        DataSource dataSource = new HikariDataSource(config);
        return YugabyteDBEngine.from(dataSource);
        */
    }

    private static void addSampleDocuments(YugabyteDBEmbeddingStore embeddingStore, EmbeddingModel embeddingModel) {
        System.out.println("📄 Adding sample documents...");

        // Sample documents with metadata
        String[] texts = {
                "YugabyteDB is a distributed SQL database built for cloud-native applications.",
                "Vector embeddings enable semantic search and similarity matching.",
                "Machine learning models can generate high-dimensional vector representations.",
                "PostgreSQL compatibility makes YugabyteDB easy to adopt for existing applications.",
                "LangChain4j provides a unified interface for working with language models."
        };

        String[] categories = {"database", "ai", "ml", "database", "framework"};
        String[] types = {"technical", "concept", "concept", "technical", "technical"};

        for (int i = 0; i < texts.length; i++) {
            Metadata metadata = new Metadata()
                    .put("category", categories[i])
                    .put("type", types[i])
                    .put("index", i);

            TextSegment segment = TextSegment.from(texts[i], metadata);
            Embedding embedding = embeddingModel.embed(segment).content();
            
            String id = embeddingStore.add(embedding, segment);
            System.out.println("  Added document " + (i + 1) + " with ID: " + id);
        }
    }

    private static void performSimilaritySearch(YugabyteDBEmbeddingStore embeddingStore, EmbeddingModel embeddingModel) {
        System.out.println("\n🔍 Performing similarity search...");

        String query = "What is a distributed database?";
        Embedding queryEmbedding = embeddingModel.embed(query).content();

        EmbeddingSearchResult<TextSegment> result = embeddingStore.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(queryEmbedding)
                        .maxResults(3)
                        .minScore(0.1)
                        .build()
        );

        System.out.println("Query: " + query);
        System.out.println("Results:");
        
        List<EmbeddingMatch<TextSegment>> matches = result.matches();
        for (int i = 0; i < matches.size(); i++) {
            EmbeddingMatch<TextSegment> match = matches.get(i);
            System.out.printf("  %d. [Score: %.3f] %s%n", 
                    i + 1, match.score(), match.embedded().text());
        }
    }

    private static void searchWithMetadataFilter(YugabyteDBEmbeddingStore embeddingStore, EmbeddingModel embeddingModel) {
        System.out.println("\n🎯 Searching with metadata filter...");

        String query = "database technology";
        Embedding queryEmbedding = embeddingModel.embed(query).content();

        // Filter for database-related content
        Filter filter = metadataKey("category").isEqualTo("database");

        EmbeddingSearchResult<TextSegment> result = embeddingStore.search(
                EmbeddingSearchRequest.builder()
                        .queryEmbedding(queryEmbedding)
                        .filter(filter)
                        .maxResults(5)
                        .build()
        );

        System.out.println("Query: " + query);
        System.out.println("Filter: category = 'database'");
        System.out.println("Results:");
        
        List<EmbeddingMatch<TextSegment>> matches = result.matches();
        int index = 1;
        for (EmbeddingMatch<TextSegment> match : matches) {
            TextSegment segment = match.embedded();
            System.out.printf("  %d. [Score: %.3f] %s (Category: %s)%n", 
                    index++, match.score(), segment.text(), 
                    segment.metadata().getString("category"));
        }
    }
}
