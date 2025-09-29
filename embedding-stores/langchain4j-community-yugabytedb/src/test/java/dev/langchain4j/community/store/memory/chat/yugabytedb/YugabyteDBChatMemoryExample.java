package dev.langchain4j.community.store.memory.chat.yugabytedb;

import dev.langchain4j.community.store.embedding.yugabytedb.YugabyteDBEngine;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.store.memory.chat.ChatMemoryStore;

import java.time.Duration;
import java.util.Arrays;
import java.util.List;

/**
 * Example demonstrating how to use YugabyteDB as a chat memory store.
 * 
 * Prerequisites:
 * 1. YugabyteDB running locally (see docker-compose.yml)
 * 2. Database accessible with proper credentials
 */
public class YugabyteDBChatMemoryExample {

    public static void main(String[] args) {
        // Step 1: Setup YugabyteDB connection
        YugabyteDBEngine engine = createYugabyteDBEngine();
        
        // Step 2: Create chat memory store with TTL
        ChatMemoryStore chatMemoryStore = YugabyteDBChatMemoryStore.builder()
                .engine(engine)
                .tableName("chat_sessions")
                .ttl(Duration.ofHours(24)) // Messages expire after 24 hours
                .createTableIfNotExists(true)
                .build();

        // Step 3: Demonstrate chat memory operations
        demonstrateChatMemoryOperations(chatMemoryStore);

        // Cleanup
        engine.close();
        
        System.out.println("✅ YugabyteDB chat memory store example completed successfully!");
    }

    private static YugabyteDBEngine createYugabyteDBEngine() {
        return YugabyteDBEngine.builder()
                .host("localhost")
                .port(5433)
                .database("yugabyte")
                .username("yugabyte")
                .password("password") // Set your password
                .maxPoolSize(10)
                .build();
    }

    private static void demonstrateChatMemoryOperations(ChatMemoryStore chatMemoryStore) {
        String sessionId = "user123-session456";
        
        System.out.println("💬 Demonstrating chat memory operations...");

        // Step 1: Create and store initial conversation
        List<ChatMessage> conversation = Arrays.asList(
                UserMessage.from("Hello, can you help me with programming?"),
                AiMessage.from("Of course! I'd be happy to help you with programming. What specific topic would you like to discuss?"),
                UserMessage.from("I'm learning Java and want to understand classes and objects."),
                AiMessage.from("Great choice! Classes and objects are fundamental concepts in Java. A class is like a blueprint that defines the structure and behavior of objects...")
        );

        // Store the conversation
        chatMemoryStore.updateMessages(sessionId, conversation);
        System.out.println("  Stored initial conversation with " + conversation.size() + " messages");

        // Step 2: Retrieve and display the conversation
        List<ChatMessage> retrievedMessages = chatMemoryStore.getMessages(sessionId);
        System.out.println("  Retrieved " + retrievedMessages.size() + " messages:");
        
        for (int i = 0; i < retrievedMessages.size(); i++) {
            ChatMessage message = retrievedMessages.get(i);
            String role = message instanceof UserMessage ? "User" : "AI";
            String text = message instanceof UserMessage ? 
                ((UserMessage) message).singleText() : 
                ((AiMessage) message).text();
            System.out.println("    " + (i + 1) + ". [" + role + "] " + text);
        }

        // Step 3: Add more messages to the conversation
        List<ChatMessage> extendedConversation = Arrays.asList(
                UserMessage.from("Hello, can you help me with programming?"),
                AiMessage.from("Of course! I'd be happy to help you with programming. What specific topic would you like to discuss?"),
                UserMessage.from("I'm learning Java and want to understand classes and objects."),
                AiMessage.from("Great choice! Classes and objects are fundamental concepts in Java. A class is like a blueprint that defines the structure and behavior of objects..."),
                UserMessage.from("Can you show me a simple example?"),
                AiMessage.from("Absolutely! Here's a simple example of a Car class:\n\n" +
                             "```java\n" +
                             "public class Car {\n" +
                             "    private String brand;\n" +
                             "    private String model;\n" +
                             "    private int year;\n" +
                             "    \n" +
                             "    public Car(String brand, String model, int year) {\n" +
                             "        this.brand = brand;\n" +
                             "        this.model = model;\n" +
                             "        this.year = year;\n" +
                             "    }\n" +
                             "    \n" +
                             "    public void startEngine() {\n" +
                             "        System.out.println(brand + \" \" + model + \" engine started!\");\n" +
                             "    }\n" +
                             "}\n" +
                             "```")
        );

        chatMemoryStore.updateMessages(sessionId, extendedConversation);
        System.out.println("  Updated conversation with " + extendedConversation.size() + " messages");

        // Step 4: Demonstrate conversation history persistence
        List<ChatMessage> finalMessages = chatMemoryStore.getMessages(sessionId);
        System.out.println("  Final conversation contains " + finalMessages.size() + " messages");

        // Step 5: Clean up - delete the conversation
        chatMemoryStore.deleteMessages(sessionId);
        System.out.println("  Deleted conversation for session: " + sessionId);

        // Step 6: Verify deletion
        List<ChatMessage> afterDeletion = chatMemoryStore.getMessages(sessionId);
        System.out.println("  Messages after deletion: " + afterDeletion.size() + " (should be 0)");

        // Step 7: Demonstrate multiple sessions
        demonstrateMultipleSessions(chatMemoryStore);
    }

    private static void demonstrateMultipleSessions(ChatMemoryStore chatMemoryStore) {
        System.out.println("\n🔀 Demonstrating multiple chat sessions...");

        // Create conversations for different users
        String[] sessionIds = {"alice-session", "bob-session", "charlie-session"};
        String[] topics = {"machine learning", "web development", "database design"};

        for (int i = 0; i < sessionIds.length; i++) {
            List<ChatMessage> sessionConversation = Arrays.asList(
                    UserMessage.from("Hi, I need help with " + topics[i]),
                    AiMessage.from("I'd be glad to help you with " + topics[i] + "! What specifically would you like to know?")
            );
            
            chatMemoryStore.updateMessages(sessionIds[i], sessionConversation);
            System.out.println("  Created session '" + sessionIds[i] + "' with topic: " + topics[i]);
        }

        // Retrieve and verify each session
        for (String sessionId : sessionIds) {
            List<ChatMessage> messages = chatMemoryStore.getMessages(sessionId);
            System.out.println("  Session '" + sessionId + "' has " + messages.size() + " messages");
        }

        // Cleanup all sessions
        for (String sessionId : sessionIds) {
            chatMemoryStore.deleteMessages(sessionId);
        }
        System.out.println("  Cleaned up all " + sessionIds.length + " sessions");
    }
}
