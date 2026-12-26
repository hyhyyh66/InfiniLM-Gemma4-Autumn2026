#include "gemma4_config.hpp"

#include <cmath>
#include <stdexcept>

namespace infinilm::models::gemma4 {

using Json = nlohmann::json;

namespace {
int64_t dimension(const Json &cfg, const char *key) {
    const auto &value = cfg.at(key);
    if (!value.is_number_integer() || value <= 0 || value > (1LL << 30)) {
        throw std::invalid_argument(std::string("invalid Gemma 4 dimension: ") + key);
    }
    return value.get<int64_t>();
}
} // namespace

TextPlan plan_text(const Json &config) {
    if (config.at("model_type") != "gemma4") {
        throw std::invalid_argument("expected model_type gemma4");
    }
    const auto &c = config.at("text_config");
    if (c.value("enable_moe_block", false)) {
        throw std::invalid_argument("dense Gemma 4 plan does not support MoE");
    }
    const auto count = dimension(c, "num_hidden_layers");
    const auto shared = c.value("num_kv_shared_layers", int64_t{0});
    const auto &types = c.at("layer_types");
    if (!types.is_array() || count != static_cast<int64_t>(types.size()) || shared < 0 || shared >= count) {
        throw std::invalid_argument("invalid layer_types or KV sharing count");
    }
    const auto ple = c.at("hidden_size_per_layer_input") == 0 ? 0 : dimension(c, "hidden_size_per_layer_input");
    TextPlan plan{dimension(c, "hidden_size"), dimension(c, "vocab_size"), dimension(c, "num_attention_heads"), ple, ple ? dimension(c, "vocab_size_per_layer_input") : 0, config.value("tie_word_embeddings", true), {}};
    const auto mid = dimension(c, "intermediate_size");
    const auto first_shared = count - shared;
    int64_t full_source = -1, local_source = -1;
    for (int64_t i = 0; i < count; ++i) {
        const auto type = types.at(i).get<std::string>();
        const bool full = type == "full_attention";
        if (!full && type != "sliding_attention") {
            throw std::invalid_argument("unknown attention type: " + type);
        }
        const auto dim = dimension(c, full ? "global_head_dim" : "head_dim");
        const bool separate = full && c.contains("num_global_key_value_heads") && !c.at("num_global_key_value_heads").is_null();
        const auto kv = dimension(c, separate ? "num_global_key_value_heads" : "num_key_value_heads");
        const auto &rope = c.at("rope_parameters").at(type);
        const auto theta = rope.at("rope_theta").get<double>();
        const auto fraction = rope.value("partial_rotary_factor", 1.0);
        if (plan.heads % kv || dim % 2 || !(theta > 0 && fraction > 0 && fraction <= 1) || std::fmod(dim * fraction, 2.0) != 0 || rope.at("rope_type") != (full ? "proportional" : "default")) {
            throw std::invalid_argument("unsupported head geometry or RoPE parameters");
        }
        // Shared layers refer back to the last unshared layer of the same type.
        auto &source = full ? full_source : local_source;
        if (i < first_shared) {
            source = i;
        }
        if (source < 0) {
            throw std::invalid_argument("shared KV has no matching source layer");
        }
        const bool wide = i >= first_shared && c.value("use_double_wide_mlp", false);
        plan.layers.push_back({dim, kv, wide ? 2 * mid : mid, full ? 0 : dimension(c, "sliding_window"),
                               source, theta, fraction, full && c.value("attention_k_eq_v", false)});
    }
    return plan;
}

} // namespace infinilm::models::gemma4
