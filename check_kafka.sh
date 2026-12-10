#!/bin/bash

echo "Checking Kafka connectivity..."
echo "Broker: $1"

if [ -z "$1" ]; then
  KAFKA_BROKER="10.128.0.7:9092"
else
  KAFKA_BROKER=$1
fi

echo "Testing TCP connectivity to $KAFKA_BROKER..."
HOST=$(echo $KAFKA_BROKER | cut -d':' -f1)
PORT=$(echo $KAFKA_BROKER | cut -d':' -f2)

# Test if port is open
nc -zv $HOST $PORT
if [ $? -eq 0 ]; then
  echo "✅ Kafka port is reachable"
else
  echo "❌ Cannot reach Kafka port - check firewall settings"
fi

# Try listing topics using kafka-topics tool if available
if command -v kafka-topics.sh &> /dev/null; then
  echo "Listing Kafka topics..."
  kafka-topics.sh --bootstrap-server $KAFKA_BROKER --list
else
  echo "kafka-topics.sh not found. Cannot list topics."
fi

# Check system info
echo "System information:"
echo "- Hostname: $(hostname)"
echo "- IP addresses: $(hostname -I)"
echo "- Kernel: $(uname -r)"
echo "- Memory: $(free -h | grep Mem | awk '{print $2}' total, $(free -h | grep Mem | awk '{print $3}') used"
