package ai.kronix.app

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private lateinit var root: LinearLayout
    private lateinit var workspace: LinearLayout
    private lateinit var sidebar: LinearLayout
    private lateinit var chatArea: LinearLayout
    private lateinit var messages: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var downloadButton: TextView
    private lateinit var progress: ProgressBar
    private lateinit var progressLabel: TextView
    private var sidebarVisible = true
    private var remoteApiKey: String? = null
    private val worker = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    private val bg = Color.rgb(20, 20, 20)
    private val panel = Color.rgb(30, 30, 30)
    private val accent = Color.rgb(16, 163, 127)
    private val primaryText = Color.rgb(236, 236, 236)
    private val secondaryText = Color.rgb(165, 165, 165)

    private external fun nativeLoadModel(path: String): String
    private external fun nativeGenerate(prompt: String, maxTokens: Int): String
    private external fun nativeHasModel(): Boolean

    companion object {
        private const val PICK_MODEL = 41
        private const val RELEASE_API =
            "https://api.github.com/repos/KroN-maker/QUEEN-ENGINE/releases/tags/queen-model-latest"
        private const val MODEL_ASSET = "queen-model.ckpt"
        init { System.loadLibrary("kronix_jni") }
    }

    private fun forty() = 40

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = bg
        window.navigationBarColor = bg
        window.decorView.systemUiVisibility = 0
        buildUi()
        val saved = File(filesDir, MODEL_ASSET)
        if (saved.exists()) {
            status.text = nativeLoadModel(saved.absolutePath)
            if (nativeHasModel()) addMessage("QUEEN", "Модель QUEEN готова. Чем займёмся?", false)
        } else {
            status.text = "QUEEN не загружен"
        }
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun rounded(color: Int, radius: Float = 18f, stroke: Int = Color.TRANSPARENT): GradientDrawable =
        GradientDrawable().apply {
            setColor(color)
            cornerRadius = dp(radius.toInt()).toFloat()
            if (stroke != Color.TRANSPARENT) setStroke(dp(1), stroke)
        }

    private fun label(value: String, size: Float, color: Int, bold: Boolean = false): TextView =
        TextView(this).apply {
            text = value
            textSize = size
            setTextColor(color)
            if (bold) setTypeface(typeface, Typeface.BOLD)
        }

    private fun action(textValue: String, filled: Boolean = false): TextView =
        label(textValue, 14f, if (filled) Color.WHITE else primaryText, true).apply {
            gravity = Gravity.CENTER
            setPadding(dp(14), dp(10), dp(14), dp(10))
            background = rounded(if (filled) accent else panel, 14f)
            isClickable = true
            isFocusable = true
        }

    private fun buildUi() {
        root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(bg)
        }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(10), dp(16), dp(10))
            setBackgroundColor(panel)
        }
        val menu = label("☰", 22f, primaryText, true).apply {
            gravity = Gravity.CENTER
            setPadding(dp(8), dp(6), dp(14), dp(6))
            setOnClickListener { toggleSidebar() }
        }
        topBar.addView(menu)
        val brand = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        brand.addView(label("KRONIX", 19f, primaryText, true))
        brand.addView(label("на движке QUEEN", 11f, secondaryText))
        topBar.addView(brand, LinearLayout.LayoutParams(0, -2, 1f))
        val newChat = action("+", false).apply {
            textSize = 22f
            setPadding(dp(13), dp(5), dp(13), dp(5))
            setOnClickListener { startNewChat() }
        }
        topBar.addView(newChat)
        root.addView(topBar, LinearLayout.LayoutParams(-1, -2))

        workspace = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        sidebar = buildSidebar()
        workspace.addView(sidebar, LinearLayout.LayoutParams(dp(220), -1))
        chatArea = buildChatArea()
        workspace.addView(chatArea, LinearLayout.LayoutParams(0, -1, 1f))
        root.addView(workspace, LinearLayout.LayoutParams(-1, 0, 1f))
        setContentView(root)
    }

    private fun buildSidebar(): LinearLayout {
        val side = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(16), dp(12), dp(12))
            setBackgroundColor(Color.rgb(24, 24, 24))
        }
        side.addView(action("＋  Новый чат").apply {
            gravity = Gravity.START or Gravity.CENTER_VERTICAL
            setOnClickListener { startNewChat() }
        }, LinearLayout.LayoutParams(-1, -2))
        side.addView(label("ИСТОРИЯ", 10f, secondaryText, true).apply {
            setPadding(dp(8), dp(26), 0, dp(10))
        })
        side.addView(label("Пока нет сохранённых чатов", 12f, secondaryText).apply {
            setPadding(dp(8), dp(4), dp(8), dp(8))
        })
        val spacer = View(this)
        side.addView(spacer, LinearLayout.LayoutParams(1, 0, 1f))
        side.addView(label("KRONIX · экспериментальная версия", 10f, secondaryText))
        return side
    }

    private fun buildChatArea(): LinearLayout {
        val area = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(14), dp(14), dp(10))
        }
        val modelHeader = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = rounded(panel, 16f)
        }
        val headerLine = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val heading = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        heading.addView(label("QUEEN", 16f, primaryText, true))
        status = label("Проверка модели…", 11f, secondaryText)
        heading.addView(status)
        headerLine.addView(heading, LinearLayout.LayoutParams(0, -2, 1f))
        downloadButton = action("↓ Скачать", true).apply {
            textSize = 12f
            setOnClickListener { downloadQueen() }
        }
        headerLine.addView(downloadButton)
        val importButton = action("Импорт", false).apply {
            textSize = 12f
            setPadding(dp(9), dp(10), dp(9), dp(10))
            setOnClickListener { chooseModel() }
        }
        val importParams = LinearLayout.LayoutParams(-2, -2).apply { leftMargin = dp(6) }
        headerLine.addView(importButton, importParams)
        val cloudButton = action("☁", false).apply {
            textSize = 15f
            setPadding(dp(10), dp(10), dp(10), dp(10))
            setOnClickListener { configureRemoteBackend() }
        }
        val cloudParams = LinearLayout.LayoutParams(-2, -2).apply { leftMargin = dp(6) }
        headerLine.addView(cloudButton, cloudParams)
        modelHeader.addView(headerLine)
        progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            visibility = View.GONE
        }
        modelHeader.addView(progress, LinearLayout.LayoutParams(-1, dp(4)).apply { topMargin = dp(10) })
        progressLabel = label("", 10f, secondaryText)
        modelHeader.addView(progressLabel)
        area.addView(modelHeader, LinearLayout.LayoutParams(-1, -2))

        scroll = ScrollView(this).apply {
            isFillViewport = true
            clipToPadding = false
        }
        messages = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(2), dp(18), dp(2), dp(18))
        }
        scroll.addView(messages)
        area.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        showWelcome()

        val composerShell = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10), dp(8), dp(10), dp(6))
            background = rounded(panel, 22f)
        }
        val composer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.BOTTOM
        }
        input = EditText(this).apply {
            hint = "Спросите что-нибудь"
            setHintTextColor(secondaryText)
            setTextColor(primaryText)
            textSize = 15f
            setSingleLine(false)
            maxLines = 5
            minLines = 1
            setPadding(dp(8), dp(8), dp(8), dp(8))
            background = null
            imeOptions = android.view.inputmethod.EditorInfo.IME_ACTION_SEND
        }
        composer.addView(input, LinearLayout.LayoutParams(0, -2, 1f))
        val send = action("↑", true).apply {
            textSize = 23f
            setPadding(dp(13), dp(4), dp(13), dp(4))
            setOnClickListener { sendMessage() }
        }
        composer.addView(send, LinearLayout.LayoutParams(-2, dp(44)))
        composerShell.addView(composer)
        val note = label("Локальная QUEEN или подключаемый удалённый GPT-OSS 20B.", 10f, secondaryText)
        note.setPadding(dp(4), dp(5), dp(4), 0)
        composerShell.addView(note)
        val composerParams = LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8) }
        area.addView(composerShell, composerParams)
        return area
    }

    private fun showWelcome() {
        messages.removeAllViews()
        val welcome = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            tag = "welcome"
            setPadding(dp(12), dp(42), dp(12), dp(42))
        }
        welcome.addView(label("KRONIX", 28f, primaryText, true).apply { gravity = Gravity.CENTER })
        welcome.addView(label("Что будем создавать сегодня?", 17f, primaryText, true).apply {
            gravity = Gravity.CENTER
            setPadding(0, dp(12), 0, dp(8))
        })
        welcome.addView(label("Скачайте модель QUEEN, чтобы начать локальный диалог.", 12f, secondaryText).apply {
            gravity = Gravity.CENTER
        })
        messages.addView(welcome)
    }

    private fun toggleSidebar() {
        sidebarVisible = !sidebarVisible
        sidebar.visibility = if (sidebarVisible) View.VISIBLE else View.GONE
    }

    private fun startNewChat() {
        showWelcome()
        input.setText("")
    }

    private fun addMessage(author: String, body: String, fromUser: Boolean) {
        if (messages.childCount == 1 && messages.getChildAt(0).tag == "welcome") {
            messages.removeAllViews()
        }
        val block = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(10), dp(12), dp(10))
        }
        block.addView(label(author, 12f, if (fromUser) accent else primaryText, true))
        block.addView(label(body, 15f, primaryText).apply {
            setPadding(0, dp(5), 0, 0)
            setTextIsSelectable(true)
        })
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = if (fromUser) Gravity.END else Gravity.START
            setPadding(0, dp(4), 0, dp(4))
        }
        val width = (resources.displayMetrics.widthPixels * if (fromUser) 0.88f else 0.96f).toInt()
        row.addView(block, LinearLayout.LayoutParams(width, -2))
        messages.addView(row)
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun sendMessage() {
        val prompt = input.text.toString().trim()
        if (prompt.isEmpty()) return
        input.setText("")
        (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(input.windowToken, 0)
        addMessage("ВЫ", prompt, true)
        val remote = remoteClientOrNull()
        if (!nativeHasModel() && remote == null) {
            addMessage("KRONIX", "Скачайте локальную QUEEN или настройте свой HTTPS-сервер GPT-OSS 20B кнопкой ☁.", false)
            return
        }
        val engineLabel = if (remote != null) "QUEEN · GPT-OSS 20B" else "QUEEN · локальная"
        addMessage(engineLabel, "Думаю…", false)
        val placeholderIndex = messages.childCount - 1
        worker.execute {
            val answer = try {
                if (remote != null) remote.reply(prompt) else nativeGenerate(prompt, 96)
            } catch (e: Exception) {
                "Ошибка генерации: ${e.message ?: "неизвестная ошибка"}"
            }
            mainHandler.post {
                if (placeholderIndex in 0 until messages.childCount) {
                    messages.removeViewAt(placeholderIndex)
                }
                addMessage(engineLabel, answer, false)
            }
        }
    }

    private fun remoteClientOrNull(): GptOssClient? {
        val prefs = getSharedPreferences("queen_remote", Context.MODE_PRIVATE)
        val endpoint = prefs.getString("base_url", "").orEmpty().trim()
        if (endpoint.isBlank()) return null
        val model = prefs.getString("model", GptOssClient.DEFAULT_MODEL).orEmpty()
        return GptOssClient(endpoint, model, remoteApiKey).takeIf { it.isConfigured() }
    }

    private fun configureRemoteBackend() {
        val prefs = getSharedPreferences("queen_remote", Context.MODE_PRIVATE)
        val form = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(4))
        }
        val endpoint = EditText(this).apply {
            hint = "HTTPS URL, например https://server.example/v1"
            setSingleLine(true)
            setText(prefs.getString("base_url", ""))
        }
        val model = EditText(this).apply {
            hint = "Имя модели"
            setSingleLine(true)
            setText(prefs.getString("model", GptOssClient.DEFAULT_MODEL))
        }
        val key = EditText(this).apply {
            hint = "Токен сервера (необязательно)"
            setSingleLine(true)
            inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD
        }
        form.addView(endpoint)
        form.addView(model)
        form.addView(key)
        AlertDialog.Builder(this)
            .setTitle("Удалённый мозг QUEEN")
            .setMessage("Укажи адрес собственного GPT-OSS сервера. Само подключение не запускает платный хостинг. Токен хранится только в памяти приложения до его закрытия.")
            .setView(form)
            .setNegativeButton("Отмена", null)
            .setNeutralButton("Отключить") { _, _ ->
                prefs.edit().remove("base_url").apply()
                remoteApiKey = null
                status.text = if (nativeHasModel()) "QUEEN · локальная" else "Удалённый сервер отключён"
            }
            .setPositiveButton("Сохранить") { _, _ ->
                val url = endpoint.text.toString().trim().trimEnd('/')
                val modelName = model.text.toString().trim().ifBlank { GptOssClient.DEFAULT_MODEL }
                if (url.startsWith("https://")) {
                    prefs.edit().putString("base_url", url).putString("model", modelName).apply()
                    remoteApiKey = key.text.toString().trim().ifBlank { null }
                    status.text = "GPT-OSS настроен · сервер проверится при первом сообщении"
                } else {
                    status.text = "Нужен HTTPS-адрес собственного сервера"
                }
            }
            .show()
    }

    private fun downloadQueen() {
        downloadButton.isEnabled = false
        downloadButton.text = "Подключение…"
        progress.visibility = View.VISIBLE
        progress.progress = 0
        progressLabel.text = "Ищем официальную сборку QUEEN на GitHub Releases…"
        worker.execute {
            var connection: HttpURLConnection? = null
            try {
                connection = (URL(RELEASE_API).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 15000
                    readTimeout = 20000
                    requestMethod = "GET"
                    setRequestProperty("Accept", "application/vnd.github+json")
                    setRequestProperty("X-GitHub-Api-Version", "2022-11-28")
                    setRequestProperty("User-Agent", "KRONIX-Android")
                }
                val releaseResponseCode = connection.responseCode
                if (releaseResponseCode == 404) {
                    throw IllegalStateException(
                        "Модель QUEEN пока не опубликована. Когда обучение завершится и мы выпустим официальный релиз, её можно будет скачать здесь."
                    )
                }
                if (releaseResponseCode !in 200..299) {
                    throw IllegalStateException("Не удалось проверить релиз QUEEN: HTTP $releaseResponseCode")
                }
                val release = JSONObject(connection.inputStream.bufferedReader().use { it.readText() })
                val assets = release.optJSONArray("assets") ?: throw IllegalStateException("В релизе нет файлов.")
                var asset: JSONObject? = null
                for (i in 0 until assets.length()) {
                    val candidate = assets.getJSONObject(i)
                    if (candidate.optString("name") == MODEL_ASSET) {
                        asset = candidate
                        break
                    }
                }
                val selected = asset ?: throw IllegalStateException(
                    "Официальная модель пока не опубликована. Нужен релиз с файлом $MODEL_ASSET."
                )
                val downloadUrl = selected.optString("browser_download_url")
                if (!downloadUrl.startsWith("https://github.com/")) {
                    throw IllegalStateException("Некорректная ссылка на модель.")
                }
                val expectedSize = selected.optLong("size", -1L)
                val expectedDigest = selected.optString("digest", "")
                val modelConnection = (URL(downloadUrl).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 15000
                    readTimeout = 60000
                    instanceFollowRedirects = true
                    setRequestProperty("User-Agent", "KRONIX-Android")
                }
                try {
                    if (modelConnection.responseCode !in 200..299) {
                        throw IllegalStateException("Не удалось скачать модель: HTTP ${modelConnection.responseCode}")
                    }
                    val total = modelConnection.contentLengthLong.takeIf { it > 0 } ?: expectedSize
                    val temporary = File(filesDir, "$MODEL_ASSET.part")
                    var downloaded = 0L
                    val digest = MessageDigest.getInstance("SHA-256")
                    modelConnection.inputStream.use { source ->
                        temporary.outputStream().buffered().use { target ->
                            val buffer = ByteArray(64 * 1024)
                            while (true) {
                                val count = source.read(buffer)
                                if (count < 0) break
                                target.write(buffer, 0, count)
                                digest.update(buffer, 0, count)
                                downloaded += count
                                if (total > 0) {
                                    val percent = ((downloaded * 100) / total).toInt().coerceIn(0, 100)
                                    mainHandler.post {
                                        progress.progress = percent
                                        progressLabel.text = "Загрузка модели: $percent%"
                                    }
                                }
                            }
                        }
                    }
                    if (expectedSize > 0 && downloaded != expectedSize) {
                        temporary.delete()
                        throw IllegalStateException("Размер файла не совпал с размером релиза.")
                    }
                    if (expectedDigest.startsWith("sha256:")) {
                        val actual = digest.digest().joinToString("") { "%02x".format(it) }
                        if (!actual.equals(expectedDigest.removePrefix("sha256:"), ignoreCase = true)) {
                            temporary.delete()
                            throw IllegalStateException("Проверка SHA-256 не пройдена. Файл удалён.")
                        }
                    }
                    val destination = File(filesDir, MODEL_ASSET)
                    if (destination.exists()) destination.delete()
                    if (!temporary.renameTo(destination)) {
                        temporary.copyTo(destination, overwrite = true)
                        temporary.delete()
                    }
                    val loadResult = nativeLoadModel(destination.absolutePath)
                    if (!nativeHasModel()) throw IllegalStateException(loadResult)
                    mainHandler.post {
                        status.text = "QUEEN готов · ${release.optString("tag_name", "релиз")}"
                        progress.progress = 100
                        progressLabel.text = "Модель скачана, проверена и загружена."
                        addMessage("СИСТЕМА", "QUEEN успешно установлен. Теперь можно общаться локально.", false)
                    }
                } finally {
                    modelConnection.disconnect()
                }
            } catch (error: Exception) {
                mainHandler.post {
                    progressLabel.text = error.message ?: "Не удалось скачать модель."
                    status.text = if (nativeHasModel()) "QUEEN загружен" else "QUEEN не загружен"
                }
            } finally {
                connection?.disconnect()
                mainHandler.post {
                    downloadButton.isEnabled = true
                    downloadButton.text = "↓ Скачать"
                }
            }
        }
    }

    private fun chooseModel() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(intent, PICK_MODEL)
    }

    @Deprecated("Retained for compatibility with the minimal no-dependency app.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != PICK_MODEL || resultCode != Activity.RESULT_OK) return
        val uri: Uri = data?.data ?: return
        worker.execute {
            try {
                val destination = File(filesDir, MODEL_ASSET)
                val sourceStream = contentResolver.openInputStream(uri)
                    ?: error("Не удалось открыть выбранный файл.")
                sourceStream.use { source ->
                    destination.outputStream().use { target -> source.copyTo(target) }
                }
                val result = nativeLoadModel(destination.absolutePath)
                mainHandler.post {
                    status.text = result
                    addMessage("СИСТЕМА", result, false)
                }
            } catch (error: Exception) {
                mainHandler.post { status.text = "Ошибка импорта: ${error.message}" }
            }
        }
    }

    override fun onDestroy() {
        worker.shutdownNow()
        super.onDestroy()
    }
}
