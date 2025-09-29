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
 * Quick test for YugabyteDB integration using PostgreSQL JDBC driver (YugabyteDB recommended approach)
 * Reference: https://docs.yugabyte.com/preview/drivers-orms/java/postgres-jdbc-reference/
 */
public class YugabyteDBQuickTest {

    public static void main(String[] args) {
        System.out.println("🚀 YugabyteDB Quick Test Starting...");
        System.out.println("Using database at: 10.150.1.75:5433");
        System.out.println("Driver approach: PostgreSQL JDBC (YugabyteDB recommended)");
        
        try {
            // Step 1: Setup YugabyteDB connection using PostgreSQL driver approach
            YugabyteDBEngine engine = YugabyteDBEngine.builder()
                    .host("10.150.1.75")          // ← Your database host
                    .port(5433)
                    .database("yugabyte")
                    .username("yugabyte")
                    .password("")                 // Adjust if you have a password
                    .maxPoolSize(5)
                    .usePostgreSQLDriver(true)    // Use PostgreSQL driver instead of YugabyteDB driver
                    .build();
            
            System.out.println("✅ Database connection created");

            // Step 2: Create embedding store
            YugabyteDBEmbeddingStore embeddingStore = YugabyteDBEmbeddingStore.builder()
                    .engine(engine)
                    .tableName("quick_test_embeddings")
                    .dimension(384) // AllMiniLmL6V2 embedding dimension
                    .metricType(MetricType.COSINE)
                    .createTableIfNotExists(true)
                    .build();
            
            System.out.println("✅ Embedding store created");

            // Step 3: Initialize embedding model
            EmbeddingModel embeddingModel = new AllMiniLmL6V2QuantizedEmbeddingModel();
            System.out.println("✅ Embedding model loaded");

            // Step 4: Add some test documents
            System.out.println("\n📄 Adding test documents...");
            
            String[] texts = {
                "YugabyteDB is a distributed SQL database for modern applications.",
                "Vector embeddings enable semantic search capabilities.",
                "LangChain4j provides AI integration for Java applications."
            };
            
            String[] categories = {"database", "ai", "framework"};
            
            for (int i = 0; i < texts.length; i++) {
                Metadata metadata = new Metadata()
                        .put("category", categories[i])
                        .put("test_run", "quick_test")
                        .put("index", i);

                TextSegment segment = TextSegment.from(texts[i], metadata);
                Embedding embedding = embeddingModel.embed(segment).content();
                
                String id = embeddingStore.add(embedding, segment);
                System.out.println("  ✅ Added: " + texts[i].substring(0, Math.min(50, texts[i].length())) + "... (ID: " + id.substring(0, 8) + "...)");
            }

            // Step 5: Test search functionality
            System.out.println("\n🔍 Testing search...");
            String query = "database technology";
            Embedding queryEmbedding = embeddingModel.embed(query).content();

            EmbeddingSearchResult<TextSegment> result = embeddingStore.search(
                    EmbeddingSearchRequest.builder()
                            .queryEmbedding(queryEmbedding)
                            .maxResults(3)
                            .minScore(0.1)
                            .build()
            );

            System.out.println("Query: '" + query + "'");
            List<EmbeddingMatch<TextSegment>> matches = result.matches();
            for (int i = 0; i < matches.size(); i++) {
                EmbeddingMatch<TextSegment> match = matches.get(i);
                System.out.printf("  %d. [Score: %.3f] %s%n", 
                        i + 1, match.score(), match.embedded().text());
            }

            // Step 6: Test metadata filtering
            System.out.println("\n🎯 Testing metadata filtering...");
            Filter filter = metadataKey("category").isEqualTo("database");

            EmbeddingSearchResult<TextSegment> filteredResult = embeddingStore.search(
                    EmbeddingSearchRequest.builder()
                            .queryEmbedding(queryEmbedding)
                            .filter(filter)
                            .maxResults(5)
                            .build()
            );

            System.out.println("Filter: category = 'database'");
            List<EmbeddingMatch<TextSegment>> filteredMatches = filteredResult.matches();
            for (int i = 0; i < filteredMatches.size(); i++) {
                EmbeddingMatch<TextSegment> match = filteredMatches.get(i);
                TextSegment segment = match.embedded();
                System.out.printf("  %d. [Score: %.3f] %s (Category: %s)%n", 
                        i + 1, match.score(), segment.text(),
                        segment.metadata().getString("category"));
            }

            // Step 7: Test removal
            System.out.println("\n🗑️ Testing removal by filter...");
            Filter removeFilter = metadataKey("test_run").isEqualTo("quick_test");
            embeddingStore.removeAll(removeFilter);
            System.out.println("✅ Cleaned up test data");

            // Cleanup
            engine.close();
            
            System.out.println("\n🎉 YugabyteDB Quick Test Completed Successfully!");
            System.out.println("\n💡 Your YugabyteDB integration is working correctly!");
            System.out.println("   Database: 10.150.1.75:5433");
            System.out.println("   Table: quick_test_embeddings");

        } catch (Exception e) {
            System.err.println("❌ Test failed: " + e.getMessage());
            e.printStackTrace();
            System.exit(1);
        }
    }
}
