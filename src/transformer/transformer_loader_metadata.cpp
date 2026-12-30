#include "tts_transformer.h"
#include "transformer/transformer_state_internal.h"
#include "transformer/transformer_internal.h"

#include <cstdio>
#include <string>

namespace qwen3_tts {

bool transformer_internal::ops::parse_config(TTSTransformer & self, struct gguf_context * ctx) {
    auto & impl = self.impl_;
    auto get_u32_any = [&](std::initializer_list<const char *> keys, int32_t default_val) -> int32_t {
        for (const char * key : keys) {
            int64_t idx = gguf_find_key(ctx, key);
            if (idx >= 0) {
                return (int32_t) gguf_get_val_u32(ctx, idx);
            }
        }
        return default_val;
    };

    auto get_f32_any = [&](std::initializer_list<const char *> keys, float default_val) -> float {
        for (const char * key : keys) {
            int64_t idx = gguf_find_key(ctx, key);
            if (idx >= 0) {
                return gguf_get_val_f32(ctx, idx);
            }
        }
        return default_val;
    };

    auto get_str_any = [&](std::initializer_list<const char *> keys, const char * default_val) -> std::string {
        for (const char * key : keys) {
            int64_t idx = gguf_find_key(ctx, key);
            if (idx >= 0 && gguf_get_kv_type(ctx, idx) == GGUF_TYPE_STRING) {
                const char * s = gguf_get_val_str(ctx, idx);
                if (s && s[0] != '\0') {
                    return std::string(s);
                }
            }
        }
        return std::string(default_val ? default_val : "");
    };

    auto get_bool_any = [&](std::initializer_list<const char *> keys, bool default_val, bool * found) -> bool {
        if (found) {
            *found = false;
        }
        for (const char * key : keys) {
            int64_t idx = gguf_find_key(ctx, key);
            if (idx < 0) {
                continue;
            }

            const enum gguf_type type = gguf_get_kv_type(ctx, idx);
            if (found) {
                *found = true;
            }

            switch (type) {
                case GGUF_TYPE_BOOL:
                    return gguf_get_val_bool(ctx, idx);
                case GGUF_TYPE_UINT8:
                    return gguf_get_val_u8(ctx, idx) != 0;
                case GGUF_TYPE_INT8:
                    return gguf_get_val_i8(ctx, idx) != 0;
                case GGUF_TYPE_UINT16:
                    return gguf_get_val_u16(ctx, idx) != 0;
                case GGUF_TYPE_INT16:
                    return gguf_get_val_i16(ctx, idx) != 0;
                case GGUF_TYPE_UINT32:
                    return gguf_get_val_u32(ctx, idx) != 0;
                case GGUF_TYPE_INT32:
                    return gguf_get_val_i32(ctx, idx) != 0;
                case GGUF_TYPE_UINT64:
                    return gguf_get_val_u64(ctx, idx) != 0;
                case GGUF_TYPE_INT64:
                    return gguf_get_val_i64(ctx, idx) != 0;
                default:
                    fprintf(stderr, "  Warning: ignoring non-numeric metadata key '%s' for boolean parse\n", key);
                    if (found) {
                        *found = false;
                    }
                    break;
            }
        }
        return default_val;
    };

    auto & cfg = impl->model.config;
    // CrispASR-converted GGUFs (cstr/qwen3-tts-*-GGUF) use the architecture prefix "qwen3tts"
    // with native Qwen3-TTS key names (d_model, n_layers, ff_dim, ...). The koboldcpp/khimaros
    // GGUFs use "qwen3-tts" with llama-convention names (embedding_length, block_count, ...).
    // Accept both: the original keys stay first, so existing models are read exactly as before.
    cfg.text_vocab_size = get_u32_any({
        "qwen3-tts.talker.text_vocab_size",
        "qwen3-tts.text.vocab_size",
        "qwen3-tts.text_vocab_size",
        "qwen3tts.talker.text_vocab_size",
    }, 151936);
    cfg.text_embd_dim = get_u32_any({
        "qwen3-tts.talker.text_hidden_size",
        "qwen3-tts.text.embedding_dim",
        "qwen3-tts.text_hidden_size",
        "qwen3tts.talker.text_hidden_size",
    }, 2048);
    cfg.hidden_size = get_u32_any({
        "qwen3-tts.talker.embedding_length",
        "qwen3-tts.embedding_length",
        "qwen3tts.talker.d_model",
    }, 1024);
    cfg.n_layers = get_u32_any({
        "qwen3-tts.talker.block_count",
        "qwen3-tts.block_count",
        "qwen3tts.talker.n_layers",
    }, 28);
    cfg.n_attention_heads = get_u32_any({
        "qwen3-tts.talker.attention.head_count",
        "qwen3-tts.attention.head_count",
        "qwen3tts.talker.n_heads",
    }, 16);
    cfg.n_key_value_heads = get_u32_any({
        "qwen3-tts.talker.attention.head_count_kv",
        "qwen3-tts.attention.head_count_kv",
        "qwen3tts.talker.n_kv_heads",
    }, 8);
    cfg.intermediate_size = get_u32_any({
        "qwen3-tts.talker.feed_forward_length",
        "qwen3-tts.feed_forward_length",
        "qwen3tts.talker.ff_dim",
    }, 3072);
    cfg.head_dim = get_u32_any({
        "qwen3-tts.talker.attention.key_length",
        "qwen3-tts.attention.key_length",
        "qwen3tts.talker.head_dim",
    }, 128);
    cfg.rms_norm_eps = get_f32_any({
        "qwen3-tts.talker.attention.layer_norm_rms_epsilon",
        "qwen3-tts.attention.layer_norm_rms_epsilon",
        "qwen3tts.talker.rms_norm_eps",
    }, 1e-6f);
    cfg.rope_theta = get_f32_any({
        "qwen3-tts.talker.rope.freq_base",
        "qwen3-tts.rope.freq_base",
        "qwen3tts.talker.rope_theta",
    }, 1000000.0f);

    cfg.codec_vocab_size = get_u32_any({
        "qwen3-tts.talker.vocab_size",
        "qwen3-tts.talker.codec_vocab_size",
        "qwen3-tts.vocab_size",
        "qwen3tts.talker.vocab_size",
    }, 3072);
    cfg.n_codebooks = get_u32_any({
        "qwen3-tts.talker.num_codebooks",
        "qwen3-tts.num_code_groups",
        "qwen3tts.talker.n_code_groups",
    }, 16);

    cfg.code_pred_layers = get_u32_any({
        "qwen3-tts.code_pred.block_count",
        "qwen3-tts.code_pred.layer_count",
        "qwen3-tts.code_predictor.layer_count",
        "qwen3tts.code_pred.n_layers",
    }, 5);
    cfg.code_pred_vocab_size = get_u32_any({
        "qwen3-tts.code_pred.vocab_size",
        "qwen3-tts.code_predictor.vocab_size",
        "qwen3tts.code_pred.vocab_size",
    }, 2048);
    cfg.code_pred_hidden_size = get_u32_any({
        "qwen3-tts.code_pred.embedding_length",
        "qwen3-tts.code_predictor.embedding_length",
        "qwen3tts.code_pred.d_model",
    }, cfg.hidden_size);
    // The CrispASR "qwen3tts" schema omits code_pred ff_dim; derive it from the talker's
    // feed-forward ratio (ff/d_model), which is identical for the talker and code_pred in the
    // Qwen3-TTS family (e.g. 6144/2048 == 3072/1024). Falls back to the talker ff if unknown.
    cfg.code_pred_intermediate_size = get_u32_any({
        "qwen3-tts.code_pred.feed_forward_length",
        "qwen3-tts.code_predictor.feed_forward_length",
        "qwen3tts.code_pred.ff_dim",
    }, cfg.hidden_size > 0
           ? (int32_t) ((int64_t) cfg.code_pred_hidden_size * cfg.intermediate_size / cfg.hidden_size)
           : cfg.intermediate_size);
    cfg.code_pred_n_attention_heads = get_u32_any({
        "qwen3-tts.code_pred.attention.head_count",
        "qwen3-tts.code_predictor.attention.head_count",
        "qwen3tts.code_pred.n_heads",
    }, cfg.n_attention_heads);
    cfg.code_pred_n_key_value_heads = get_u32_any({
        "qwen3-tts.code_pred.attention.head_count_kv",
        "qwen3-tts.code_predictor.attention.head_count_kv",
        "qwen3tts.code_pred.n_kv_heads",
    }, cfg.n_key_value_heads);
    // Qwen3-TTS projects a 1024-wide predictor to 16 heads of 128.
    // Its input width divided by head count would silently halve each head.
    const int64_t norm = gguf_find_tensor(ctx, "code_pred.blk.0.attn_q_norm.weight");
    const int32_t inferred_head_dim = norm >= 0 ? (int32_t) gguf_get_tensor_ne(ctx, norm)[0] : cfg.head_dim;
    cfg.code_pred_head_dim = get_u32_any({
        "qwen3-tts.code_pred.attention.key_length",
        "qwen3-tts.code_predictor.attention.key_length",
        "qwen3tts.code_pred.head_dim",
    }, inferred_head_dim);
    cfg.code_pred_rms_norm_eps = get_f32_any({
        "qwen3-tts.code_pred.attention.layer_norm_rms_epsilon",
        "qwen3-tts.code_predictor.attention.layer_norm_rms_epsilon",
        "qwen3tts.code_pred.rms_norm_eps",
    }, cfg.rms_norm_eps);
    cfg.code_pred_rope_theta = get_f32_any({
        "qwen3-tts.code_pred.rope.freq_base",
        "qwen3-tts.code_predictor.rope.freq_base",
        "qwen3tts.code_pred.rope_theta",
    }, cfg.rope_theta);

    cfg.codec_pad_id = get_u32_any({
        "qwen3-tts.codec.pad_id",
        "qwen3tts.talker.codec_pad_id",
    }, 2148);
    cfg.codec_bos_id = get_u32_any({
        "qwen3-tts.codec.bos_id",
        "qwen3tts.talker.codec_bos_id",
    }, 2149);
    cfg.codec_eos_id = get_u32_any({
        "qwen3-tts.codec.eos_id",
        "qwen3-tts.codec.eos_token_id",
        "qwen3tts.talker.codec_eos_token_id",
    }, 2150);

    cfg.tts_bos_token_id = get_u32_any({
        "qwen3-tts.text.tts_bos_id",
        "qwen3-tts.tts_bos_token_id",
        "qwen3-tts.tts.bos_token_id",
        "qwen3-tts.tts.bos_id",
        "qwen3tts.tts_bos_token_id",
    }, 151672);
    cfg.tts_eos_token_id = get_u32_any({
        "qwen3-tts.text.tts_eos_id",
        "qwen3-tts.tts_eos_token_id",
        "qwen3-tts.tts.eos_token_id",
        "qwen3-tts.tts.eos_id",
        "qwen3tts.tts_eos_token_id",
    }, 151673);
    cfg.tts_pad_token_id = get_u32_any({
        "qwen3-tts.text.tts_pad_id",
        "qwen3-tts.tts_pad_token_id",
        "qwen3-tts.tts.pad_token_id",
        "qwen3-tts.tts.pad_id",
        "qwen3tts.tts_pad_token_id",
    }, 151671);

    cfg.codec_think_id = get_u32_any({
        "qwen3-tts.codec.think_id",
        "qwen3-tts.codec_think_id",
        "qwen3tts.talker.codec_think_id",
    }, 2154);
    cfg.codec_nothink_id = get_u32_any({
        "qwen3-tts.codec.nothink_id",
        "qwen3-tts.codec_nothink_id",
        "qwen3tts.talker.codec_nothink_id",
    }, 2155);
    cfg.codec_think_bos_id = get_u32_any({
        "qwen3-tts.codec.think_bos_id",
        "qwen3-tts.codec_think_bos_id",
        "qwen3tts.talker.codec_think_bos_id",
    }, 2156);
    cfg.codec_think_eos_id = get_u32_any({
        "qwen3-tts.codec.think_eos_id",
        "qwen3-tts.codec_think_eos_id",
        "qwen3tts.talker.codec_think_eos_id",
    }, 2157);

    cfg.english_language_id = get_u32_any({
        "qwen3-tts.language.english_id",
        "qwen3-tts.codec.language.english_id",
        "qwen3-tts.language_id",
    }, 2050);

    cfg.tts_model_type = transformer_internal::normalize_speaker_name(get_str_any({
        "qwen3-tts.model_type",
        "qwen3-tts.tts_model_type",
        "qwen3tts.tts_model_type",
    }, "base"));
    cfg.supports_instruction = get_bool_any({
        "qwen3-tts.supports_instruction",
        "qwen3-tts.instruction_supported",
        "qwen3-tts.instruct_supported",
    }, false, &cfg.has_supports_instruction);
    cfg.speaker_id_map.clear();

    fprintf(stderr, "  Codec IDs: pad=%d, bos=%d, eos=%d, think=%d, nothink=%d, think_bos=%d, think_eos=%d\n",
            cfg.codec_pad_id, cfg.codec_bos_id, cfg.codec_eos_id,
            cfg.codec_think_id, cfg.codec_nothink_id, cfg.codec_think_bos_id, cfg.codec_think_eos_id);
    fprintf(stderr, "  TTS model type: %s\n", cfg.tts_model_type.c_str());
    if (cfg.has_supports_instruction) {
        fprintf(stderr, "  Metadata supports_instruction: %s\n", cfg.supports_instruction ? "true" : "false");
    }

    int64_t mrope_idx = gguf_find_key(ctx, "qwen3-tts.talker.rope.mrope_section");
    if (mrope_idx < 0) {
        mrope_idx = gguf_find_key(ctx, "qwen3-tts.rope.mrope_section");
    }
    if (mrope_idx < 0) {
        mrope_idx = gguf_find_key(ctx, "qwen3tts.talker.mrope_section");
    }
    if (mrope_idx >= 0) {
        const int32_t * mrope_data = (const int32_t *) gguf_get_arr_data(ctx, mrope_idx);
        if (mrope_data) {
            for (int i = 0; i < 3; ++i) {
                cfg.mrope_section[i] = mrope_data[i];
            }
            cfg.use_mrope = true;
        }
    }

    int64_t spk_count_idx = gguf_find_key(ctx, "qwen3-tts.speaker.count");
    int32_t spk_count = 0;
    if (spk_count_idx >= 0) {
        const enum gguf_type spk_count_type = gguf_get_kv_type(ctx, spk_count_idx);
        if (spk_count_type == GGUF_TYPE_UINT32) {
            spk_count = (int32_t) gguf_get_val_u32(ctx, spk_count_idx);
        } else if (spk_count_type == GGUF_TYPE_INT32) {
            spk_count = gguf_get_val_i32(ctx, spk_count_idx);
        }
    }
    if (spk_count > 0) {
        for (int32_t i = 0; i < spk_count; ++i) {
            char name_key[64];
            char id_key[64];
            snprintf(name_key, sizeof(name_key), "qwen3-tts.speaker.%d.name", i);
            snprintf(id_key, sizeof(id_key), "qwen3-tts.speaker.%d.id", i);
            int64_t name_idx = gguf_find_key(ctx, name_key);
            int64_t id_idx = gguf_find_key(ctx, id_key);
            if (name_idx < 0 || id_idx < 0) {
                continue;
            }
            if (gguf_get_kv_type(ctx, name_idx) != GGUF_TYPE_STRING) {
                continue;
            }
            const char * raw_name = gguf_get_val_str(ctx, name_idx);
            if (!raw_name || raw_name[0] == '\0') {
                continue;
            }

            int32_t spk_id = -1;
            const enum gguf_type id_type = gguf_get_kv_type(ctx, id_idx);
            if (id_type == GGUF_TYPE_UINT32) {
                spk_id = (int32_t) gguf_get_val_u32(ctx, id_idx);
            } else if (id_type == GGUF_TYPE_INT32) {
                spk_id = gguf_get_val_i32(ctx, id_idx);
            } else {
                continue;
            }
            if (spk_id < 0) {
                continue;
            }

            cfg.speaker_id_map[transformer_internal::normalize_speaker_name(raw_name)] = spk_id;
        }
    }

    if (cfg.speaker_id_map.empty()) {
        int64_t names_idx = gguf_find_key(ctx, "qwen3-tts.codec.speaker_names");
        int64_t ids_idx = gguf_find_key(ctx, "qwen3-tts.codec.speaker_ids");
        // CrispASR stores speaker names and codec token IDs as parallel arrays.
        if (names_idx < 0 && ids_idx < 0) {
            names_idx = gguf_find_key(ctx, "qwen3tts.spk_names");
            ids_idx = gguf_find_key(ctx, "qwen3tts.spk_token_ids");
        }
        if (names_idx >= 0 && ids_idx >= 0 &&
            gguf_get_kv_type(ctx, names_idx) == GGUF_TYPE_ARRAY &&
            gguf_get_kv_type(ctx, ids_idx) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(ctx, names_idx) == GGUF_TYPE_STRING) {
            const size_t n_names = gguf_get_arr_n(ctx, names_idx);
            const size_t n_ids = gguf_get_arr_n(ctx, ids_idx);
            const size_t n = std::min(n_names, n_ids);
            const enum gguf_type id_arr_type = gguf_get_arr_type(ctx, ids_idx);
            const void * id_data = gguf_get_arr_data(ctx, ids_idx);

            for (size_t i = 0; i < n; ++i) {
                const char * raw_name = gguf_get_arr_str(ctx, names_idx, i);
                if (!raw_name || raw_name[0] == '\0') {
                    continue;
                }

                int32_t spk_id = -1;
                if (id_arr_type == GGUF_TYPE_INT32 && id_data) {
                    spk_id = ((const int32_t *) id_data)[i];
                } else if (id_arr_type == GGUF_TYPE_UINT32 && id_data) {
                    spk_id = (int32_t) ((const uint32_t *) id_data)[i];
                } else {
                    continue;
                }
                if (spk_id < 0) {
                    continue;
                }

                cfg.speaker_id_map[transformer_internal::normalize_speaker_name(raw_name)] = spk_id;
            }
        }
    }

    if (cfg.tts_model_type == "base" && !cfg.speaker_id_map.empty()) {
        cfg.tts_model_type = "custom_voice";
        fprintf(stderr, "  TTS model type inferred from speaker metadata: %s\n", cfg.tts_model_type.c_str());
    }

    if (!cfg.speaker_id_map.empty()) {
        fprintf(stderr, "  CustomVoice speakers loaded: %zu\n", cfg.speaker_id_map.size());
    }

    return true;
}

} // namespace qwen3_tts
