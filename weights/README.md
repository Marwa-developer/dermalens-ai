# Exact ResNet checkpoint shards

The managed Git host limits individual tracked files to 32 MiB. These `.bin` parts are exact consecutive byte ranges from the original serialized ResNet checkpoints, not compressed, quantized, or retrained weights. `manifest.json` records the original byte counts and SHA-256 digests. The API concatenates and verifies a checkpoint into a temporary cache before inference.
