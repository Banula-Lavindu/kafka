from pykafka import KafkaClient
import logging
import time
import socket

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Kafka broker address
KAFKA_BROKER = "10.128.0.7:9092"
TOPIC = "cctv"

def test_kafka_connection():
    """Test if we can connect to Kafka and see the topic"""
    try:
        logger.info(f"Attempting to connect to Kafka broker at {KAFKA_BROKER}")
        client = KafkaClient(hosts=KAFKA_BROKER, socket_timeout_ms=10000)
        
        # Check if topics exist
        logger.info(f"Available topics: {client.topics}")
        
        if TOPIC.encode() in client.topics:
            logger.info(f"Topic '{TOPIC}' exists")
            
            # Try to create a consumer
            topic = client.topics[TOPIC.encode()]
            consumer = topic.get_simple_consumer(
                consumer_timeout_ms=5000,
                auto_commit_enable=True,
                reset_offset_on_start=True,
                consumer_group=f'test-consumer-{socket.gethostname()}'
            )
            
            logger.info("Consumer created successfully, waiting for messages...")
            
            # Try to consume messages
            message_count = 0
            start_time = time.time()
            timeout = 30  # Wait for 30 seconds max
            
            while time.time() - start_time < timeout:
                for message in consumer:
                    if message:
                        message_count += 1
                        logger.info(f"Received message from partition {message.partition}, offset {message.offset}")
                        if message_count >= 5:  # Stop after 5 messages
                            break
                if message_count >= 5:
                    break
                time.sleep(1)
            
            if message_count > 0:
                logger.info(f"Successfully received {message_count} messages")
            else:
                logger.warning("No messages received within timeout period")
                
        else:
            logger.error(f"Topic '{TOPIC}' does not exist")
            
    except Exception as e:
        logger.error(f"Error testing Kafka connection: {e}", exc_info=True)

if __name__ == "__main__":
    test_kafka_connection()
