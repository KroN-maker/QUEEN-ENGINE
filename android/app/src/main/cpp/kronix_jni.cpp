#include <jni.h>

#include "queen/neural/model.hpp"
#include "queen/neural/sampling.hpp"
#include "queen/tokenizer/byte_tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace {
std::unique_ptr<queen::neural::Model> g_model;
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
        const auto& cfg = loaded.config();
        g_model = std::make_unique<queen::neural::Model>(std::move(loaded));
        const std::string message = "Модель загружена. Контекст: " +
            std::to_string(cfg.context_length) + ", шагов обучения: " +
            std::to_string(g_model->training_steps()) + ".";
        return env->NewStringUTF(message.c_str());
    } catch (const std::exception& error) {
        g_model.reset();
        const std::string message = std::string("Не удалось загрузить модель: ") + error.what();
        return env->NewStringUTF(message.c_str());
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_kronix_app_MainActivity_nativeGenerate(JNIEnv* env, jobject, jstring prompt, jint requested_tokens) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model) return env->NewStringUTF("Сначала загрузите файл модели QUEEN (.ckpt).");
    try {
        queen::tokenizer::ByteTokenizer tokenizer;
        const std::string input = to_utf8(env, prompt);
        const auto encoded = tokenizer.encode(input);
        std::vector<std::uint32_t> context(encoded.begin(), encoded.end());
        if (context.empty()) return env->NewStringUTF("Введите сообщение.");
        const std::size_t context_limit = g_model->config().context_length;
        const std::size_t max_new = static_cast<std::size_t>(std::clamp(requested_tokens, 1, 128));
        std::vector<std::uint32_t> generated;
        generated.reserve(max_new);

        for (std::size_t step = 0; step < max_new; ++step) {
            if (context.size() > context_limit) {
                context.erase(context.begin(), context.end() - static_cast<std::ptrdiff_t>(context_limit));
            }
            const auto logits = g_model->forward(context);
            if (logits.empty() || logits.back().empty()) break;
            const auto& last = logits.back();
            const queen::neural::SamplingConfig sampling_config{0.8F, 24U, 5U};
            const auto next = queen::neural::sample_next_token(
                last, context, g_sampling_rng, sampling_config);
            generated.push_back(next);
            context.push_back(next);
        }
        const std::string raw = tokenizer.decode(std::vector<std::uint16_t>(generated.begin(), generated.end()));
        const std::string response = clean_utf8(raw);
        if (response.empty()) {
            return env->NewStringUTF("Модель выдала нечитаемую последовательность байтов. Это исследовательская сборка: качество зависит от обучения весов.");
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
