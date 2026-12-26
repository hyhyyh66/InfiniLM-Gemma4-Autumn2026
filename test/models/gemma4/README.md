# Dense Gemma 4 checkpoint preflight

Run from the InfiniLM repository root with Python 3.10+ and a C++17 compiler.

```bash
git submodule update --init --depth 1 third_party/json
c++ -std=c++17 -Ithird_party/json/include -Icsrc/models/gemma4 \
  csrc/models/gemma4/gemma4_config.cpp \
  csrc/models/gemma4/gemma4_attention.cpp \
  csrc/models/gemma4/gemma4_checkpoint.cpp \
  test/models/gemma4/check_manifest.cpp -o check_manifest
python test/models/gemma4/test_headers.py
python test/models/gemma4/verify.py ./check_manifest "$MODEL_DIR"
```

Set `MODEL_DIR` to one shared checkpoint directory containing its original
`config.json` and safetensors files. The verifier checks the shard index,
reads only the length-prefixed JSON headers and passes a name-to-shape map
to C++. For an offline audit, pass `--shapes /path/to/shapes.json` with a
mapping such as `{"model.language_model.norm.weight": [1536], ...}`. This
mode skips the shard checks. The eight rejection tests per model cover missing,
extra and malformed weights, the unified family, MoE, and invalid layer,
KV source and head metadata.

The layout planner uses one persistent K and V allocation per producing layer.
Sliding layers retain at most the configured window. The trailing shared layers
reference the last matching producer. Full attention keeps the full context.
The reported bytes assume one BF16 sequence of 2048 input and 128 generated
tokens, excluding workspace, allocator padding and model weights.

This module handles metadata only. Model registration, parameter binding,
runtime cache writes and C550 forward kernels are still separate work.
