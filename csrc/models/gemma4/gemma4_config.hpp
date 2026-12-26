#pragma once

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
};

struct KVLayout {
    std::vector<KVSlot> layers;
    uint64_t elements;
};

// Persistent state for one sequence, in elements. Prefill scratch is separate.
KVLayout plan_kv(const TextPlan &plan, uint64_t max_tokens);

using Shape = std::vector<int64_t>;
using Manifest = std::map<std::string, Shape>;
Manifest expected_checkpoint(const nlohmann::json &config);
void validate_checkpoint(const Manifest &expected, const Manifest &actual);

} // namespace infinilm::models::gemma4
