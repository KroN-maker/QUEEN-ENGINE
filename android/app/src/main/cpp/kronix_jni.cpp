#include <jni.h>

#include "queen/neural/model.hpp"
#include "queen/neural/sampling.hpp"
#include "queen/tokenizer/bpe_tokenizer.hpp"
#include "queen/tokenizer/byte_tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::unique_ptr<queen::neural::Model> g_model;
std::unique_ptr<queen::tokenizer::BpeTokenizer> g_bpe_tokenizer;
std::mutex g_mutex;
std::mt19937_64 g_sampling_rng{std::random_device{}()};

std::string to_utf8(JNIEnv* env, jstring value) {
    if (value == nullptr) return {};
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr) return {};
    std::string result(chars);
    env->ReleaseStringUTFChars(value, chars);
    return result;
}

bool valid_utf8_sequence(const unsigned char* s, std::size_t remaining, std::size_t& length) {
    const unsigned char c = s[0];
    if (c <= 0x7f) { length = 1; return c != 0; }
    if (c >= 0xc2 && c <= 0xdf) length = 2;
    else if (c >= 0xe0 && c <= 0xef) length = 3;
    else if (c >= 0xf0 && c <= 0xf4) length = 4;
    else return false;
    if (remaining < length) return false;
    for (std::size_t i = 1; i < length; ++i) {
        if ((s[i] & 0xc0) != 0x80) return false;
    }
    if (length == 3 && c == 0xe0 && s[1] < 0xa0) return false;
    if (length == 3 && c == 0xed && s[1] >= 0xa0) return false;
    if (length == 4 && c == 0xf0 && s[1] < 0x90) return false;
    if (length == 4 && c == 0xf4 && s[1] >= 0x90) return false;
    return true;
}

std::string clean_utf8(const std::string& input) {
    std::string output;
    for (std::size_t i = 0; i < input.size();) {
        std::size_t length = 0;
        const auto* bytes = reinterpret_cast<const unsigned char*>(input.data() + i);
        if (valid_utf8_sequence(bytes, input.size() - i, length)) {
            output.append(input, i, length);
            i += length;
        } else {
            ++i;
        }
    }
    return output;
}
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_kronix_app_MainActivity_nativeLoadModel(JNIEnv* env, jobject, jstring path) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
        const std::string file_path = to_utf8(env, path);
        if (file_path.empty()) return env->NewStringUTF("Путь к файлу модели пуст.");
        auto loaded = queen::neural::Model::load(file_path);
        if (loaded.config().vocabulary_size != 256U) {
            return env->NewStringUTF("Это не byte-модель. Для новой модели выберите checkpoint .ckpt и BPE-словарь .bpe.");
        }
        const auto& cfg = loaded.config();
        auto replacement = std::make_unique<queen::neural::Model>(std::move(loaded));
        g_model = std::move(replacement);
        g_bpe_tokenizer.reset();
        const std::string message = "Старая byte-модель загружена. Словарь: 256 байт, контекст: " +
            std::to_string(cfg.context_length) + ", шагов: " +
            std::to_string(g_model->training_steps()) + ".";
        return env->NewStringUTF(message.c_str());
    } catch (const std::exception& error) {
        const std::string message = std::string("Не удалось загрузить модель: ") + error.what();
        return env->NewStringUTF(message.c_str());
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_kronix_app_MainActivity_nativeLoadBpeModel(
    JNIEnv* env, jobject, jstring checkpoint_path, jstring tokenizer_path) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
        const std::string model_file = to_utf8(env, checkpoint_path);
        const std::string tokenizer_file = to_utf8(env, tokenizer_path);
        if (model_file.empty() || tokenizer_file.empty()) {
            return env->NewStringUTF("Нужны оба файла: BPE checkpoint .ckpt и словарь .bpe.");
        }

        // Load both components before replacing the currently active model.
        auto tokenizer = std::make_unique<queen::tokenizer::BpeTokenizer>(tokenizer_file);
        auto loaded = queen::neural::Model::load(model_file);
        const auto& cfg = loaded.config();
        if (cfg.vocabulary_size != tokenizer->vocabulary_size() ||
            tokenizer->vocabulary_size() != cfg.vocabulary_size ||
            cfg.initialization_seed != tokenizer->fingerprint()) {
            return env->NewStringUTF("Checkpoint не соответствует этому BPE-словарю. Выбери обе части одной пары из одного запуска обучения.");
        }

        auto replacement = std::make_unique<queen::neural::Model>(std::move(loaded));
        const auto active_vocabulary = tokenizer->active_vocabulary_size();
        g_model = std::move(replacement);
        g_bpe_tokenizer = std::move(tokenizer);

        const std::string message =
            "Новая BPE-модель QUEEN загружена. Ёмкость: " +
            std::to_string(cfg.vocabulary_size) + " токенов, активных: " +
            std::to_string(active_vocabulary) + ", контекст: " +
            std::to_string(cfg.context_length) + ", шагов: " +
            std::to_string(g_model->training_steps()) + ".";
        return env->NewStringUTF(message.c_str());
    } catch (const std::exception& error) {
        const std::string message = std::string("Не удалось загрузить BPE-модель: ") + error.what();
        return env->NewStringUTF(message.c_str());
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_kronix_app_MainActivity_nativeGenerate(JNIEnv* env, jobject, jstring prompt, jint requested_tokens) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model) return env->NewStringUTF("Сначала загрузите модель QUEEN.");
    try {
        const std::string input = to_utf8(env, prompt);
        std::vector<std::uint32_t> context;

        if (g_bpe_tokenizer) {
            context = g_bpe_tokenizer->encode(input);
        } else {
            queen::tokenizer::ByteTokenizer tokenizer;
            const auto encoded = tokenizer.encode(input);
            context.assign(encoded.begin(), encoded.end());
        }

        if (context.empty()) return env->NewStringUTF("Введите сообщение.");
        const std::size_t context_limit = g_model->config().context_length;
        const std::size_t max_new = static_cast<std::size_t>(std::clamp(requested_tokens, 1, 128));
        std::vector<std::uint32_t> generated;
        generated.reserve(max_new);

        for (std::size_t step = 0; step < max_new; ++step) {
            if (context.size() > context_limit) {
                context.erase(context.begin(),
                              context.end() - static_cast<std::ptrdiff_t>(context_limit));
            }
            const auto logits = g_model->forward_last_logits(context);
            if (logits.size() != g_model->config().vocabulary_size) {
                throw std::runtime_error("Размер выходного словаря модели некорректен");
            }

            std::vector<float> sampling_logits;
            if (g_bpe_tokenizer) {
                const auto active = g_bpe_tokenizer->active_vocabulary_size();
                sampling_logits.assign(logits.begin(),
                    logits.begin() + static_cast<std::ptrdiff_t>(active));
            } else {
                sampling_logits = logits;
            }

            const queen::neural::SamplingConfig sampling_config{0.8F, 40U, 5U};
            const auto next = queen::neural::sample_next_token(
                sampling_logits, context, g_sampling_rng, sampling_config);
            generated.push_back(next);
            context.push_back(next);
        }

        std::string raw;
        if (g_bpe_tokenizer) {
            raw = g_bpe_tokenizer->decode(generated);
        } else {
            queen::tokenizer::ByteTokenizer tokenizer;
            std::vector<queen::tokenizer::ByteTokenizer::Token> byte_tokens;
            byte_tokens.reserve(generated.size());
            for (const auto token : generated) {
                if (token > 255U) throw std::runtime_error("Byte-модель выдала токен вне диапазона 0..255");
                byte_tokens.push_back(static_cast<queen::tokenizer::ByteTokenizer::Token>(token));
            }
            raw = tokenizer.decode(byte_tokens);
        }

        const std::string response = clean_utf8(raw);
        if (response.empty()) {
            return env->NewStringUTF("Модель выдала нечитаемый текст. Качество зависит от обучения весов.");
        }
        return env->NewStringUTF(response.c_str());
    } catch (const std::exception& error) {
        const std::string message = std::string("Ошибка генерации: ") + error.what();
        return env->NewStringUTF(message.c_str());
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_ai_kronix_app_MainActivity_nativeHasModel(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_model ? JNI_TRUE : JNI_FALSE;
}
