package ai.kronix.app

import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

/**
 * Optional remote GPT-OSS backend for QUEEN.
 *
 * The app never downloads model weights. It talks to an OpenAI-compatible
 * server (for example vLLM) controlled by the user.
 */
class GptOssClient(
    private val baseUrl: String,
    private val model: String = "openai/gpt-oss-20b",
    private val apiKey: String? = null,
    private val timeoutMs: Int = 120_000
) {
    fun isConfigured(): Boolean =
        baseUrl.startsWith("https://") || baseUrl.startsWith("http://10.0.2.2:")

    fun reply(userText: String, systemPrompt: String = DEFAULT_SYSTEM_PROMPT): String {
        require(isConfigured()) {
            "Для удалённой QUEEN укажи HTTPS-адрес своего сервера GPT-OSS."
        }
        val endpoint = baseUrl.trimEnd('/') + "/chat/completions"
        val payload = JSONObject()
            .put("model", model)
            .put("messages", JSONArray()
                .put(JSONObject().put("role", "system").put("content", systemPrompt))
                .put(JSONObject().put("role", "user").put("content", userText)))
            .put("max_tokens", 512)
            .put("temperature", 0.7)

        val connection = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 15_000
            readTimeout = timeoutMs
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "application/json")
            setRequestProperty("User-Agent", "KRONIX-Android")
            if (!apiKey.isNullOrBlank()) {
                setRequestProperty("Authorization", "Bearer $apiKey")
            }
        }
        try {
            connection.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
            val code = connection.responseCode
            val stream = if (code in 200..299) connection.inputStream else connection.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                throw IllegalStateException("GPT-OSS сервер ответил HTTP $code: ${body.take(500)}")
            }
            val root = JSONObject(body)
            return root.getJSONArray("choices")
                .getJSONObject(0)
                .getJSONObject("message")
                .getString("content")
                .trim()
                .ifEmpty { "Модель вернула пустой ответ." }
        } finally {
            connection.disconnect()
        }
    }

    companion object {
        const val DEFAULT_MODEL = "openai/gpt-oss-20b"
        const val DEFAULT_SYSTEM_PROMPT =
            "Ты QUEEN, самостоятельный ИИ-помощник проекта KRONIX. " +
            "Отвечай по-русски, дружелюбно, честно и ясно. " +
            "Не утверждай, что выполнила действия, если они не были выполнены."
    }
}
