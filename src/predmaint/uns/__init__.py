"""
The Unified Namespace: plant data as MQTT topics with Sparkplug B payloads. `sparkplug_b_pb2` is generated from the
official Eclipse Tahu schema (`sparkplug_b.proto`, EPL-2.0) with grpcio-tools:

    uvx --from grpcio-tools python -m grpc_tools.protoc --proto_path=. --python_out=. --pyi_out=. sparkplug_b.proto
"""
