package dev.langchain4j.community.store.embedding.yugabytedb;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;

import java.util.List;

/**
 * Example demonstrating YugabyteDB embedding store usage.
 * 
 * This demonstrates how to:
 * 1. Set up YugabyteDB embedding store
 * 2. Ingest documents and create embeddings
 * 3. Perform similarity search
 */
public class YugabyteDBRAGExample {

    // This example demonstrates basic YugabyteDB embedding store setup and usage

    public static void main(String[] args) {
        // Step 1: Setup YugabyteDB embedding store
        YugabyteDBEngine engine = createYugabyteDBEngine();
        YugabyteDBEmbeddingStore embeddingStore = createEmbeddingStore(engine);

        // Step 2: Setup embedding model
        EmbeddingModel embeddingModel = new AllMiniLmL6V2QuantizedEmbeddingModel();

        // Step 3: Ingest sample documents
        ingestDocuments(embeddingStore, embeddingModel);

        // Step 4: Demonstrate basic search functionality
        demonstrateEmbeddingSearch(embeddingStore, embeddingModel);

        // Cleanup
        engine.close();
        
        System.out.println("✅ YugabyteDB embedding store example completed!");
    }

    private static YugabyteDBEngine createYugabyteDBEngine() {
        return YugabyteDBEngine.builder()
                .host("localhost")
                .port(5433)
                .database("yugabyte")
                .username("yugabyte")
                .password("password")
                .build();
    }

    private static YugabyteDBEmbeddingStore createEmbeddingStore(YugabyteDBEngine engine) {
        return YugabyteDBEmbeddingStore.builder()
                .engine(engine)
                .tableName("rag_documents")
                .dimension(384) // AllMiniLmL6V2 dimension
                .metricType(MetricType.COSINE)
                .createTableIfNotExists(true)
                .build();
    }


    private static void ingestDocuments(YugabyteDBEmbeddingStore embeddingStore, EmbeddingModel embeddingModel) {
        System.out.println("📚 Ingesting documents into YugabyteDB...");

        // Sample documents about YugabyteDB and databases
        List<Document> documents = List.of(
                Document.from(
                        "YugabyteDB is an open-source, high-performance, distributed SQL database built for cloud-native applications. " +
                        "It supports both SQL (YSQL) and NoSQL (YCQL) APIs and provides horizontal scalability with strong consistency.",
                        Metadata.from("source", "yugabyte-overview")
                ),
                Document.from(
                        "YugabyteDB uses a distributed architecture with automatic sharding and replication. " +
                        "It provides ACID transactions across multiple nodes and supports geographic distribution for low-latency access.",
                        Metadata.from("source", "yugabyte-architecture")
                ),
                Document.from(
                        "The pgvector extension in PostgreSQL and YugabyteDB enables vector similarity search. " +
                        "It supports various distance metrics including cosine similarity, Euclidean distance, and dot product.",
                        Metadata.from("source", "pgvector-guide")
                ),
                Document.from(
                        "LangChain4j is a Java library for building AI-powered applications. " +
                        "It provides integrations with various LLMs, embedding models, and vector databases including YugabyteDB.",
                        Metadata.from("source", "langchain4j-intro")
                ),
                Document.from(
                        "Retrieval-Augmented Generation (RAG) combines the power of large language models with external knowledge bases. " +
                        "It retrieves relevant context from vector databases and uses it to generate more accurate and informed responses.",
                        Metadata.from("source", "rag-explanation")
                )
        );

        // Create ingestor
        EmbeddingStoreIngestor ingestor = EmbeddingStoreIngestor.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .build();

        // Ingest all documents
        ingestor.ingest(documents);
        
        System.out.println("✅ Documents ingested successfully!");
    }

    private static void demonstrateEmbeddingSearch(YugabyteDBEmbeddingStore embeddingStore, EmbeddingModel embeddingModel) {
        System.out.println("\n🔍 Demonstrating embedding search:");
        System.out.println("=".repeat(50));

        String query = "What is YugabyteDB?";
        Embedding queryEmbedding = embeddingModel.embed(query).content();
        
        EmbeddingSearchRequest request = EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(3)
                .build();
        
        EmbeddingSearchResult<TextSegment> searchResult = embeddingStore.search(request);
        List<EmbeddingMatch<TextSegment>> results = searchResult.matches();
        
        System.out.println("Query: " + query);
        System.out.println("Found " + results.size() + " relevant results:");
        
        for (int i = 0; i < results.size(); i++) {
            EmbeddingMatch<TextSegment> result = results.get(i);
            System.out.println("\n" + (i + 1) + ". Score: " + result.score());
            System.out.println("   Text: " + result.embedded().text().substring(0, Math.min(100, result.embedded().text().length())) + "...");
            System.out.println("-".repeat(80));
        }
    }

}
