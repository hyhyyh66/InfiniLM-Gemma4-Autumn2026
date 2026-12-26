#include "gemma4_config.hpp"

#include <stdexcept>

namespace infinilm::models::gemma4 {
namespace {
using Json = nlohmann::json;

void projection(Manifest &m, const std::string &path, int64_t out, int64_t in, bool clipped) {
    m[path + ".linear.weight"] = {out, in};
    if (clipped) {
        for (auto suffix : {".input_min", ".input_max", ".output_min", ".output_max"}) {
            m[path + suffix] = {};
        }
    }
}

void norms(Manifest &m, const std::string &p, int64_t h) {
    for (auto name : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
        m[p + name + ".weight"] = {h};
    }
}

void language(Manifest &m, const TextPlan &plan) {
    const auto h = plan.hidden, d = plan.ple_dim;
    const std::string base = "model.language_model.";
    m[base + "embed_tokens.weight"] = {plan.vocab, h};
    m[base + "norm.weight"] = {h};
    if (!plan.tied) {
        m["lm_head.weight"] = {plan.vocab, h};
    }
    if (d) {
        const auto width = d * static_cast<int64_t>(plan.layers.size());
        m[base + "embed_tokens_per_layer.weight"] = {plan.ple_vocab, width};
        m[base + "per_layer_model_projection.weight"] = {width, h};
        m[base + "per_layer_projection_norm.weight"] = {d};
    }
    for (size_t i = 0; i < plan.layers.size(); ++i) {
        const auto &l = plan.layers[i];
        const auto p = base + "layers." + std::to_string(i) + ".";
        norms(m, p, h);
        m[p + "layer_scalar"] = {1};
        m[p + "mlp.down_proj.weight"] = {h, l.intermediate};
        m[p + "mlp.gate_proj.weight"] = m[p + "mlp.up_proj.weight"] = {l.intermediate, h};
        const auto a = p + "self_attn.";
        m[a + "q_norm.weight"] = m[a + "k_norm.weight"] = {l.head_dim};
        m[a + "q_proj.weight"] = {plan.heads * l.head_dim, h};
        m[a + "o_proj.weight"] = {h, plan.heads * l.head_dim};
        // The published files include K/V tensors even on cache-sharing layers.
        m[a + "k_proj.weight"] = {l.kv_heads * l.head_dim, h};
        if (!l.key_is_value) {
            m[a + "v_proj.weight"] = {l.kv_heads * l.head_dim, h};
        }
        if (d) {
            m[p + "per_layer_input_gate.weight"] = {d, h};
            m[p + "per_layer_projection.weight"] = {h, d};
            m[p + "post_per_layer_input_norm.weight"] = {h};
        }
    }
}

int64_t dim(const Json &c, const char *key) {
    const auto &v = c.at(key);
    if (!v.is_number_integer() || v <= 0 || v > (1 << 20)) {
        throw std::invalid_argument(std::string("invalid encoder dimension: ") + key);
    }
    return v.get<int64_t>();
}

void vision(Manifest &m, const Json &c, int64_t hidden) {
    const auto h = dim(c, "hidden_size"), mid = dim(c, "intermediate_size");
    const auto d = dim(c, "head_dim"), patch = dim(c, "patch_size");
    const auto q = dim(c, "num_attention_heads") * d, kv = dim(c, "num_key_value_heads") * d;
    const bool clip = c.value("use_clipped_linears", false);
    const std::string base = "model.vision_tower.";
    m["model.embed_vision.embedding_projection.weight"] = {hidden, h};
    m[base + "patch_embedder.input_proj.weight"] = {h, 3 * patch * patch};
    m[base + "patch_embedder.position_embedding_table"] = {2, dim(c, "position_embedding_size"), h};
    if (c.value("standardize", false)) {
        m[base + "std_bias"] = m[base + "std_scale"] = {h};
    }
    const auto layers = dim(c, "num_hidden_layers");
    for (int64_t i = 0; i < layers; ++i) {
        const auto p = base + "encoder.layers." + std::to_string(i) + ".";
        norms(m, p, h);
        m[p + "self_attn.q_norm.weight"] = m[p + "self_attn.k_norm.weight"] = {d};
        projection(m, p + "self_attn.q_proj", q, h, clip);
        projection(m, p + "self_attn.k_proj", kv, h, clip);
        projection(m, p + "self_attn.v_proj", kv, h, clip);
        projection(m, p + "self_attn.o_proj", h, q, clip);
        projection(m, p + "mlp.gate_proj", mid, h, clip);
        projection(m, p + "mlp.up_proj", mid, h, clip);
        projection(m, p + "mlp.down_proj", h, mid, clip);
    }
}

void audio(Manifest &m, const Json &c, int64_t hidden) {
    const auto h = dim(c, "hidden_size"), out = dim(c, "output_proj_dims");
    const auto heads = dim(c, "num_attention_heads");
    const auto channels = c.at("subsampling_conv_channels").get<Shape>();
    if (channels.size() != 2 || channels[0] <= 0 || channels[1] <= 0 || channels[0] % 4 || channels[0] > (1 << 20) || channels[1] > (1 << 20) || h % heads) {
        throw std::invalid_argument("invalid audio channels or head count");
    }
    const bool clip = c.value("use_clipped_linears", true);
    const std::string base = "model.audio_tower.";
    m["model.embed_audio.embedding_projection.weight"] = {hidden, out};
    m[base + "output_proj.weight"] = {out, h};
    m[base + "output_proj.bias"] = {out};
    const auto sub = base + "subsample_conv_projection.";
    m[sub + "input_proj_linear.weight"] = {h, channels[0] / 4 * channels[1]};
    for (size_t i = 0; i < channels.size(); ++i) {
        const auto p = sub + "layer" + std::to_string(i);
        m[p + ".conv.weight"] = {channels[i], i ? channels[0] : 1, 3, 3};
        m[p + ".norm.weight"] = {channels[i]};
    }
    const auto layers = dim(c, "num_hidden_layers");
    for (int64_t i = 0; i < layers; ++i) {
        const auto p = base + "layers." + std::to_string(i) + ".";
        for (auto ff : {"feed_forward1.", "feed_forward2."}) {
            projection(m, p + ff + "ffw_layer_1", 4 * h, h, clip);
            projection(m, p + ff + "ffw_layer_2", h, 4 * h, clip);
            m[p + ff + "post_layer_norm.weight"] = m[p + ff + "pre_layer_norm.weight"] = {h};
        }
        for (auto name : {"norm_out", "norm_pre_attn", "norm_post_attn", "lconv1d.conv_norm", "lconv1d.pre_layer_norm"}) {
            m[p + name + ".weight"] = {h};
        }
        m[p + "lconv1d.depthwise_conv1d.weight"] = {h, 1, dim(c, "conv_kernel_size")};
        projection(m, p + "lconv1d.linear_start", 2 * h, h, clip);
        projection(m, p + "lconv1d.linear_end", h, h, clip);
        for (auto name : {"q_proj", "k_proj", "v_proj", "post"}) {
            projection(m, p + "self_attn." + name, h, h, clip);
        }
        m[p + "self_attn.relative_k_proj.weight"] = {h, h};
        m[p + "self_attn.per_dim_scale"] = {h / heads};
    }
}
} // namespace

Manifest expected_checkpoint(const nlohmann::json &config) {
    const auto plan = plan_text(config);
    Manifest result;
    language(result, plan);
    vision(result, config.at("vision_config"), plan.hidden);
    if (config.contains("audio_config") && !config.at("audio_config").is_null()) {
        audio(result, config.at("audio_config"), plan.hidden);
    }
    return result;
}

void validate_checkpoint(const Manifest &expected, const Manifest &actual) {
    for (const auto &[name, shape] : expected) {
        const auto it = actual.find(name);
        if (it == actual.end()) {
            throw std::invalid_argument("missing tensor: " + name);
        }
        if (it->second != shape) {
            throw std::invalid_argument("shape mismatch: " + name);
        }
    }
    for (const auto &entry : actual) {
        if (!expected.count(entry.first)) {
            throw std::invalid_argument("unexpected tensor: " + entry.first);
        }
    }
}

} // namespace infinilm::models::gemma4
