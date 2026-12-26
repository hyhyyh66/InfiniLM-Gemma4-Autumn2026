#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

struct LayerPlan {
    int64_t head_dim, kv_heads, intermediate, window, kv_source;
    double theta, rotary_fraction;
    bool key_is_value;
};

struct TextPlan {
    int64_t hidden, vocab, heads, ple_dim, ple_vocab;
    bool tied;
    std::vector<LayerPlan> layers;
};

// Accepts ModelConfig::get_config_json(). No tensor allocation or weight I/O.
TextPlan plan_text(const nlohmann::json &config);

struct KVSlot {
    uint64_t key_offset, value_offset, capacity;
    size_t producer;
};

struct KVLayout {
    std::vector<KVSlot> layers;
    uint64_t elements;
    uint64_t max_tokens;
};

// Persistent state for one sequence, in elements. Prefill scratch is separate.
KVLayout plan_kv(const TextPlan &plan, uint64_t max_tokens);

// Token positions are absolute. Offsets address a flat device buffer in elements.
struct KVSpan {
    uint64_t position, count, key_offset, value_offset;
};

struct KVStep {
    size_t producer;
    uint64_t stride, past;
    // Read history in order, then use the producer's current K/V directly.
    // Only after ALL dependent layers finish may the producer commit writes.
    std::array<KVSpan, 2> history, writes;

    // The caller supplies a device-local copy operation. Source tensors are
    // contiguous [count, kv_heads, head_dim]; all offsets are in elements.
    template <class Copy>
    void commit(Copy &&copy) const {
        for (const auto &span : writes) {
            if (span.count) {
                copy(span.key_offset, span.value_offset, (span.position - past) * stride, span.count * stride);
            }
        }
    }
};

KVStep plan_step(const KVLayout &layout, size_t layer, uint64_t past, uint64_t count);

using Shape = std::vector<int64_t>;
using Manifest = std::map<std::string, Shape>;
Manifest expected_checkpoint(const nlohmann::json &config);
void validate_checkpoint(const Manifest &expected, const Manifest &actual);

} // namespace infinilm::models::gemma4
