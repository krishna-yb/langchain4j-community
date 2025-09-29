#!/bin/bash

echo "🧪 YugabyteDB Test Runner with Detailed Logging"
echo "==============================================="

# Set Java 17
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-17.0.14.0.7-3.el8.x86_64
export PATH=$JAVA_HOME/bin:$PATH

echo "☕ Using Java version:"
java -version | head -1

echo ""
echo "🔧 Database connection: 10.150.1.75:5433"

# Test database connectivity first
echo ""
echo "1️⃣ Testing database connectivity..."
if psql -h 10.150.1.75 -p 5433 -U yugabyte -d yugabyte -c "SELECT 'Ready for tests' as status;" -t > /dev/null 2>&1; then
    echo "✅ YugabyteDB connection successful"
else
    echo "❌ Cannot connect to YugabyteDB - tests will fail"
    exit 1
fi

echo ""
echo "2️⃣ Available Test Classes:"
echo "=========================="
find src/test -name "*IT.java" -exec basename {} \; | sort

echo ""
echo "3️⃣ Choose Test to Run:"
echo "======================"
echo "1. YugabyteDBConnectionIT (PostgreSQL JDBC driver tests)"
echo "2. YugabyteDBEmbeddingStorePerformanceIT (Performance tests)"
echo "3. YugabyteDBRAGWorkflowIT (RAG pipeline tests)"
echo "4. YugabyteDBEmbeddingStoreComprehensiveIT (All features)"
echo "5. YugabyteDBEmbeddingStoreAdvancedIT (Advanced scenarios)"
echo "6. All Integration Tests"
echo "7. Unit Tests Only (no database connection)"

echo ""
read -p "Choose test (1-7): " choice

cd /home/krishna/code/langchain4j-community

case $choice in
    1)
        echo ""
        echo "🧪 Running YugabyteDBConnectionIT..."
        echo "===================================="
        echo "This test will:"
        echo "• Test PostgreSQL JDBC driver connection (recommended)"
        echo "• Test YugabyteDB driver connection (alternative)"
        echo "• Test connection pooling with HikariCP"
        echo "• Verify pgvector extension"
        echo ""
        
        mvn test -pl embedding-stores/langchain4j-community-yugabytedb \
            -Dtest=YugabyteDBConnectionIT \
            -Denforcer.skip=true \
            -Dorg.slf4j.simpleLogger.log.dev.langchain4j=DEBUG \
            -Dorg.slf4j.simpleLogger.showDateTime=true \
            -Dorg.slf4j.simpleLogger.dateTimeFormat="HH:mm:ss"
        ;;
    2)
        echo ""
        echo "🧪 Running YugabyteDBEmbeddingStorePerformanceIT..."
        echo "=================================================="
        echo "This test will:"
        echo "• Test bulk insertion (100+ documents)"
        echo "• Test concurrent operations (5 threads)"
        echo "• Test large dataset search (200+ documents)"
        echo "• Test high-dimensional embeddings (768-dim)"
        echo ""
        
        mvn test -pl embedding-stores/langchain4j-community-yugabytedb \
            -Dtest=YugabyteDBEmbeddingStorePerformanceIT \
            -Denforcer.skip=true \
            -Dorg.slf4j.simpleLogger.log.dev.langchain4j=DEBUG
        ;;
    3)
        echo ""
        echo "🧪 Running YugabyteDBRAGWorkflowIT..."
        echo "==================================="
        echo "This test will:"
        echo "• Test complete RAG pipeline"
        echo "• Test document chunking"
        echo "• Test embedding generation and storage"
        echo "• Test metadata-based RAG filtering"
        echo ""
        
        mvn test -pl embedding-stores/langchain4j-community-yugabytedb \
            -Dtest=YugabyteDBRAGWorkflowIT \
            -Denforcer.skip=true \
            -Dorg.slf4j.simpleLogger.log.dev.langchain4j=DEBUG
        ;;
    4)
        echo ""
        echo "🧪 Running YugabyteDBEmbeddingStoreComprehensiveIT..."
        echo "==================================================="
        echo "This test will:"
        echo "• Test all distance metrics (COSINE, EUCLIDEAN, DOT_PRODUCT)"
        echo "• Test complex metadata scenarios"
        echo "• Test edge cases and minimal content"
        echo "• Test consistency across operations"
        echo ""
        
        mvn test -pl embedding-stores/langchain4j-community-yugabytedb \
            -Dtest=YugabyteDBEmbeddingStoreComprehensiveIT \
            -Denforcer.skip=true \
            -Dorg.slf4j.simpleLogger.log.dev.langchain4j=DEBUG
        ;;
    5)
        echo ""
        echo "🧪 Running YugabyteDBEmbeddingStoreAdvancedIT..."
        echo "==============================================="
        echo "This test will:"
        echo "• Test multiple embedding store isolation"
        echo "• Test complex filter combinations"
        echo "• Test UUID and special metadata types"
        echo "• Test high-dimensional embeddings"
        echo ""
        
        mvn test -pl embedding-stores/langchain4j-community-yugabytedb \
            -Dtest=YugabyteDBEmbeddingStoreAdvancedIT \
            -Denforcer.skip=true \
            -Dorg.slf4j.simpleLogger.log.dev.langchain4j=DEBUG
        ;;
    6)
        echo ""
        echo "🧪 Running All Integration Tests..."
        echo "=================================="
        echo "This will run all tests that connect to YugabyteDB:"
        echo "• Connection tests"
        echo "• Performance tests"
        echo "• RAG workflow tests"
        echo "• Comprehensive tests"
        echo "• Advanced tests"
        echo ""
        
        mvn test -pl embedding-stores/langchain4j-community-yugabytedb \
            -Dtest="*IT" \
            -Denforcer.skip=true \
            -Dorg.slf4j.simpleLogger.log.dev.langchain4j=DEBUG \
            -Dorg.slf4j.simpleLogger.showDateTime=true
        ;;
    7)
        echo ""
        echo "🧪 Running Unit Tests Only..."
        echo "============================="
        echo "This will run tests that don't need database connection:"
        echo "• MetadataStorageConfigTest"
        echo "• YugabyteDBMetadataFilterMapperTest"
        echo ""
        
        mvn test -pl embedding-stores/langchain4j-community-yugabytedb \
            -Dtest="*Test" \
            -Denforcer.skip=true \
            -Dorg.slf4j.simpleLogger.log.dev.langchain4j=DEBUG
        ;;
    *)
        echo "❌ Invalid choice. Please select 1-7."
        exit 1
        ;;
esac

echo ""
echo "🎉 Test execution completed!"
echo ""
echo "💡 Understanding the output:"
echo "============================"
echo "• [INFO] lines show Maven build progress"
echo "• Test method names show what's being tested"
echo "• ✅ lines show successful operations"
echo "• [DEBUG] lines show detailed internal operations"
echo "• Final summary shows: Tests run, Failures, Errors, Skipped"
echo ""
echo "🔍 If tests fail:"
echo "• Check database connection to 10.150.1.75:5433"
echo "• Verify pgvector extension is installed"
echo "• Check for any ERROR messages in the output"

