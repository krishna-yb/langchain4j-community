-- Setup script for YugabyteDB with pgvector extension
-- Run this after starting YugabyteDB

-- Enable the vector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create a sample database for testing (optional)
-- CREATE DATABASE langchain4j_test;

-- Grant permissions to yugabyte user
GRANT ALL PRIVILEGES ON DATABASE yugabyte TO yugabyte;

-- Example: Create embeddings table manually (optional - the integration can auto-create)
/*
CREATE TABLE IF NOT EXISTS embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    content TEXT,
    metadata JSONB DEFAULT '{}',
    embedding vector(384)
);

-- Create vector index for efficient similarity search
CREATE INDEX IF NOT EXISTS embeddings_embedding_idx 
ON embeddings USING ivfflat (embedding vector_cosine_ops);
*/

-- Verify the setup
SELECT version();
SELECT * FROM pg_extension WHERE extname = 'vector';
