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
import android.widget.*
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import kotlin.math.max

class MainActivity : Activity() {
    private lateinit var root: LinearLayout
    private lateinit var content: LinearLayout
    private lateinit var messages: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var attachedLabel: TextView
    private lateinit var progressBox: LinearLayout
    private lateinit var progressBar: ProgressBar
    private lateinit var progressText: TextView
    private lateinit var sendButton: TextView
    private var attachedPhoto: File? = null
    private var codeMode = false
    private var downloading = false
    private var pendingBpeCheckpoint: File? = null
    private var pendingBpeStem: String? = null
    private val worker = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val bg = Color.rgb(17, 18, 20)
    private val panel = Color.rgb(29, 31, 35)
    private val panel2 = Color.rgb(39, 42, 47)
    private val accent = Color.rgb(16, 163, 127)
    private val primaryText = Color.rgb(239, 240, 243)
    private val secondaryText = Color.rgb(158, 163, 172)
    private val prefsName = "kronix_offline"
    private val historyKey = "chat_history"
    private val modelName = "queen-model.ckpt"
    private val bpeCheckpointPrefix = "queen_bpe_import_"
    private val libraryDir by lazy { File(filesDir, "library").apply { mkdirs() } }

    private external fun nativeLoadModel(path: String): String
    private external fun nativeLoadBpeModel(checkpointPath: String, tokenizerPath: String): String
    private external fun nativeGenerate(prompt: String, maxTokens: Int): String
    private external fun nativeHasModel(): Boolean

    companion object {
        private const val PICK_MODEL = 41
        private const val PICK_PHOTO = 42
        private const val PICK_BPE_CHECKPOINT = 43
        private const val PICK_BPE_TOKENIZER = 44
        init { System.loadLibrary("kronix_jni") }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = bg
        window.navigationBarColor = bg
        showChat()
        val settings = getSharedPreferences(prefsName, MODE_PRIVATE)
        val bpeCheckpointName = settings.getString("active_bpe_checkpoint", null)
        val bpeTokenizerName = settings.getString("active_bpe_tokenizer", null)
        val bpeCheckpoint = bpeCheckpointName?.let { File(filesDir, it) }
        val bpeTokenizer = bpeTokenizerName?.let { File(filesDir, it) }
        val model = File(filesDir, modelName)
        if (bpeCheckpoint?.isFile == true && bpeTokenizer?.isFile == true) {
            status.text = nativeLoadBpeModel(bpeCheckpoint.absolutePath, bpeTokenizer.absolutePath)
            if (nativeHasModel()) addMessage("QUEEN", "Новая BPE-модель загружена. Чат работает локально.", false, false)
        } else if (model.exists()) {
            status.text = nativeLoadModel(model.absolutePath)
            if (nativeHasModel()) addMessage("QUEEN", "Я загружена на этом устройстве. Чат работает локально.", false, false)
        } else {
            status.text = "Модель не установлена"
            addMessage("KRONIX", "Привет! Я KRONIX. Открой Настройки → Мозг, чтобы установить модель QUEEN.", false, false)
        }
        restoreHistory()
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    private fun rounded(color: Int, radius: Int = 20) = GradientDrawable().apply {
        setColor(color); cornerRadius = dp(radius).toFloat()
    }
    private fun text(value: String, size: Float = 14f, color: Int = primaryText, bold: Boolean = false) =
        TextView(this).apply {
            text = value; textSize = size; setTextColor(color)
            if (bold) setTypeface(typeface, Typeface.BOLD)
        }
    private fun pill(value: String, filled: Boolean = false): TextView =
        text(value, 13f, if (filled) Color.WHITE else primaryText, true).apply {
            gravity = Gravity.CENTER; setPadding(dp(15), dp(10), dp(15), dp(10))
            background = rounded(if (filled) accent else panel2, 22)
            isClickable = true; isFocusable = true
        }
    private fun page(title: String, subtitle: String? = null): LinearLayout {
        root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(bg) }
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(18), dp(14), dp(18), dp(14))
        }
        val titles = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        titles.addView(text(title, 21f, primaryText, true))
        if (subtitle != null) titles.addView(text(subtitle, 11f, secondaryText))
        header.addView(titles, LinearLayout.LayoutParams(0, -2, 1f))
        header.addView(pill("⚙").apply { setOnClickListener { showSettings() } })
        root.addView(header)
        content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(14), dp(6), dp(14), dp(12)) }
        root.addView(content, LinearLayout.LayoutParams(-1, 0, 1f))
        return root
    }
    private fun card(): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; setPadding(dp(15), dp(14), dp(15), dp(14))
        background = rounded(panel, 19)
    }
    private fun row(): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
    }
    private fun line(parent: LinearLayout) { parent.addView(View(this).apply { setBackgroundColor(Color.rgb(51,53,58)) },
        LinearLayout.LayoutParams(-1, dp(1)).apply { topMargin = dp(12); bottomMargin = dp(12) }) }

    private fun showChat() {
        page("KRONIX", "Твой локальный ИИ · приватный режим")
        val modelCard = card()
        val modelRow = row()
        val modelInfo = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        modelInfo.addView(text("QUEEN · МОЗГ", 13f, primaryText, true))
        status = text("Проверка модели…", 11f, secondaryText)
        modelInfo.addView(status)
        modelRow.addView(modelInfo, LinearLayout.LayoutParams(0, -2, 1f))
        modelRow.addView(pill("Настроить").apply { setOnClickListener { showBrain() } })
        modelCard.addView(modelRow)
        content.addView(modelCard)

        scroll = ScrollView(this).apply { isFillViewport = true; clipToPadding = false }
        messages = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(0, dp(14), 0, dp(14)) }
        scroll.addView(messages)
        content.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f).apply { weight = 1f })

        val composer = card()
        attachedLabel = text("", 11f, secondaryText)
        composer.addView(attachedLabel)
        val inputRow = row()
        input = EditText(this).apply {
            hint = "Спросите что-нибудь…"; setHintTextColor(secondaryText); setTextColor(primaryText)
            textSize = 15f; maxLines = 5; minLines = 1; setPadding(dp(4), dp(8), dp(4), dp(8))
            background = null; imeOptions = android.view.inputmethod.EditorInfo.IME_ACTION_SEND
        }
        inputRow.addView(input, LinearLayout.LayoutParams(0, -2, 1f))
        inputRow.addView(pill("↑", true).apply { textSize = 20f; setOnClickListener { sendMessage() } })
        composer.addView(inputRow)
        val tools = row()
        tools.addView(pill("＋ Фото").apply { setOnClickListener { choosePhoto() } })
        tools.addView(pill(if (codeMode) "✓ Код" else "{ } Код").apply {
            setOnClickListener { codeMode = !codeMode; showChatPreserving() }
        }, LinearLayout.LayoutParams(-2, -2).apply { leftMargin = dp(8) })
        composer.addView(tools)
        content.addView(composer)
        val nav = row().apply { gravity = Gravity.CENTER; setPadding(0, dp(9), 0, 0) }
        nav.addView(pill("Чат", true))
        nav.addView(pill("Библиотека").apply { setOnClickListener { showLibrary() } }, LinearLayout.LayoutParams(-2,-2).apply { leftMargin=dp(8) })
        nav.addView(pill("Настройки").apply { setOnClickListener { showSettings() } }, LinearLayout.LayoutParams(-2,-2).apply { leftMargin=dp(8) })
        content.addView(nav)
        setContentView(root)
    }
    private fun showChatPreserving() {
        val old = input.text.toString()
        showChat()
        restoreHistory()
        input.setText(old)
        input.setSelection(old.length)
    }

    private fun addMessage(author: String, body: String, fromUser: Boolean, save: Boolean = true) {
        val bubble = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(dp(13), dp(10), dp(13), dp(10))
            background = rounded(if (fromUser) Color.rgb(34, 54, 49) else panel, 18)
        }
        bubble.addView(text(author, 11f, if (fromUser) Color.rgb(99, 218, 180) else secondaryText, true))
        bubble.addView(text(body, 15f).apply { setPadding(0, dp(5), 0, 0); setTextIsSelectable(true) })
        val holder = row().apply { gravity = if (fromUser) Gravity.END else Gravity.START; setPadding(0, dp(4), 0, dp(4)) }
        holder.addView(bubble, LinearLayout.LayoutParams((resources.displayMetrics.widthPixels * .91f).toInt(), -2))
        messages.addView(holder)
        if (save) saveMessage(author, body, fromUser)
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    }
    private fun saveMessage(author: String, body: String, fromUser: Boolean) {
        val prefs = getSharedPreferences(prefsName, Context.MODE_PRIVATE)
        val arr = try { JSONArray(prefs.getString(historyKey, "[]")) } catch (_: Exception) { JSONArray() }
        arr.put(JSONObject().put("author", author).put("body", body).put("user", fromUser))
        while (arr.length() > 300) arr.remove(0)
        prefs.edit().putString(historyKey, arr.toString()).apply()
    }
    private fun restoreHistory() {
        val arr = try { JSONArray(getSharedPreferences(prefsName, Context.MODE_PRIVATE).getString(historyKey, "[]")) } catch (_: Exception) { JSONArray() }
        for (i in 0 until arr.length()) {
            val m = arr.optJSONObject(i) ?: continue
            addMessage(m.optString("author","KRONIX"), m.optString("body"), m.optBoolean("user"), false)
        }
    }
    private fun sendMessage() {
        val question = input.text.toString().trim()
        if (question.isEmpty()) return
        val photo = attachedPhoto
        input.setText(""); attachedPhoto = null; attachedLabel.text = ""
        (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager).hideSoftInputFromWindow(input.windowToken, 0)
        val userText = if (photo != null) "$question\n[Прикреплён файл изображения: ${photo.name}]" else question
        addMessage("ВЫ", if (photo != null) "📷 ${photo.name}\n$question" else question, true)
        if (!nativeHasModel()) {
            addMessage("KRONIX", "Сначала установите модель QUEEN в разделе Настройки → Мозг.", false); return
        }
        val prompt = if (codeMode) "Ты помощник-программист. Пиши аккуратный, полный код, объясняй ошибки и приводи примеры.\n$userText" else userText
        val loading = text("QUEEN думает…", 12f, secondaryText)
        messages.addView(loading); scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
        worker.execute {
            val answer = try { nativeGenerate(prompt, 128) } catch (e: Exception) { "Ошибка генерации: ${e.message ?: "неизвестно"}" }
            mainHandler.post {
                messages.removeView(loading)
                addMessage("QUEEN", if (photo != null) "Я получила файл, но текущая версия модели умеет обрабатывать только текст. Для понимания содержимого фото нужен мультимодальный модуль.\n\n$answer" else answer, false)
            }
        }
    }

    private fun choosePhoto() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "image/*" }
        startActivityForResult(intent, PICK_PHOTO)
    }
    private fun chooseModel() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "*/*" }
        startActivityForResult(intent, PICK_MODEL)
    }
    private fun chooseBpeCheckpoint() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "*/*" }
        startActivityForResult(intent, PICK_BPE_CHECKPOINT)
    }
    private fun chooseBpeTokenizer() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "*/*" }
        startActivityForResult(intent, PICK_BPE_TOKENIZER)
    }
    @Deprecated("Document picker callback")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != Activity.RESULT_OK) return
        val uri = data?.data ?: return
        if (requestCode == PICK_PHOTO) {
            worker.execute {
                try {
                    val name = "photo_${System.currentTimeMillis()}.jpg"
                    val out = File(libraryDir, name)
                    contentResolver.openInputStream(uri)?.use { src -> out.outputStream().use { src.copyTo(it) } } ?: error("Не удалось открыть фото")
                    mainHandler.post { attachedPhoto = out; attachedLabel.text = "📎 Фото готово: ${out.name} · нажмите отправить" }
                } catch (e: Exception) { mainHandler.post { toast("Не удалось прикрепить фото: ${e.message}") } }
            }
        } else if (requestCode == PICK_MODEL) {
            worker.execute {
                try {
                    val tmp = File(filesDir, "$modelName.part")
                    contentResolver.openInputStream(uri)?.use { src -> tmp.outputStream().buffered().use { src.copyTo(it) } } ?: error("Не удалось открыть файл")
                    val dest = File(filesDir, modelName); if (dest.exists()) dest.delete()
                    check(tmp.renameTo(dest)) { "Не удалось сохранить модель" }
                    val result = nativeLoadModel(dest.absolutePath)
                    if (result.startsWith("Старая byte-модель загружена")) {
                        getSharedPreferences(prefsName, MODE_PRIVATE).edit()
                            .remove("active_bpe_checkpoint")
                            .remove("active_bpe_tokenizer")
                            .apply()
                    }
                    mainHandler.post { status.text = result; toast(if (nativeHasModel()) "QUEEN загружена" else result); showBrain() }
                } catch (e: Exception) { mainHandler.post { toast("Ошибка импорта: ${e.message}") } }
            }
        } else if (requestCode == PICK_BPE_CHECKPOINT) {
            worker.execute {
                try {
                    val stem = bpeCheckpointPrefix + System.currentTimeMillis()
                    val dest = File(filesDir, "$stem.ckpt")
                    contentResolver.openInputStream(uri)?.use { src -> dest.outputStream().buffered().use { src.copyTo(it) } } ?: error("Не удалось открыть BPE checkpoint")
                    check(dest.length() > 56L) { "BPE checkpoint пуст или повреждён" }
                    pendingBpeCheckpoint = dest
                    pendingBpeStem = stem
                    mainHandler.post {
                        toast("Checkpoint принят. Теперь выбери соответствующий файл .bpe из того же архива.")
                        chooseBpeTokenizer()
                    }
                } catch (e: Exception) { mainHandler.post { toast("Ошибка импорта checkpoint: ${e.message}") } }
            }
        } else if (requestCode == PICK_BPE_TOKENIZER) {
            val checkpoint = pendingBpeCheckpoint
            val stem = pendingBpeStem
            if (checkpoint == null || stem == null) {
                toast("Сначала выбери BPE checkpoint .ckpt")
                return
            }
            worker.execute {
                try {
                    val tokenizerFile = File(filesDir, "$stem.bpe")
                    contentResolver.openInputStream(uri)?.use { src -> tokenizerFile.outputStream().buffered().use { src.copyTo(it) } } ?: error("Не удалось открыть BPE-словарь")
                    check(tokenizerFile.length() >= 16L) { "BPE-словарь пуст или повреждён" }
                    val result = nativeLoadBpeModel(checkpoint.absolutePath, tokenizerFile.absolutePath)
                    check(result.startsWith("Новая BPE-модель QUEEN загружена")) { result }
                    getSharedPreferences(prefsName, MODE_PRIVATE).edit()
                        .putString("active_bpe_checkpoint", checkpoint.name)
                        .putString("active_bpe_tokenizer", tokenizerFile.name)
                        .apply()
                    pendingBpeCheckpoint = null
                    pendingBpeStem = null
                    mainHandler.post { status.text = result; toast("BPE-модель QUEEN загружена"); showBrain() }
                } catch (e: Exception) { mainHandler.post { toast("Ошибка загрузки BPE-пары: ${e.message}") } }
            }
        }
    }

    private fun showSettings() {
        page("Настройки", "Персонализация KRONIX")
        val appearance = card()
        appearance.addView(text("ВНЕШНИЙ ВИД", 11f, secondaryText, true))
        appearance.addView(text("Тёмная тема · мягкие скругления · компактные панели", 14f).apply { setPadding(0,dp(8),0,0) })
        content.addView(appearance)
        val brain = card()
        brain.addView(text("МОЗГ QUEEN", 15f, primaryText, true))
        brain.addView(text("Модель, память и загрузка", 12f, secondaryText).apply { setPadding(0,dp(4),0,dp(10)) })
        brain.addView(pill("Открыть мозг", true).apply { setOnClickListener { showBrain() } })
        content.addView(brain, LinearLayout.LayoutParams(-1,-2).apply { topMargin=dp(10) })
        val library = card()
        library.addView(text("ПАМЯТЬ И БИБЛИОТЕКА", 15f, primaryText, true))
        library.addView(text("Файлы, фотографии и документы, сохранённые в приложении", 12f, secondaryText).apply { setPadding(0,dp(4),0,dp(10)) })
        library.addView(pill("Открыть библиотеку").apply { setOnClickListener { showLibrary() } })
        content.addView(library, LinearLayout.LayoutParams(-1,-2).apply { topMargin=dp(10) })
        content.addView(pill("Вернуться в чат").apply { setOnClickListener { showChat() } }, LinearLayout.LayoutParams(-2,-2).apply { topMargin=dp(16) })
        setContentView(root)
    }

    private fun showBrain() {
        page("Мозг QUEEN", "Управление локальной моделью")
        val info = card()
        info.addView(text("СОСТОЯНИЕ", 11f, secondaryText, true))
        info.addView(text(if (nativeHasModel()) "Модель загружена на устройстве" else "Модель ещё не установлена", 15f, primaryText, true).apply { setPadding(0,dp(6),0,dp(4)) })
        info.addView(text("После установки модель хранится в памяти телефона и может работать без сети.", 12f, secondaryText))
        content.addView(info)
        val download = card()
        download.addView(text("Загрузить мозг", 16f, primaryText, true))
        download.addView(text("Скачивание с отображением прогресса, скорости и оставшегося времени. Для загрузки нужен проверенный адрес файла модели.", 12f, secondaryText).apply { setPadding(0,dp(5),0,dp(12)) })
        download.addView(pill("↓  Скачать мозг").apply { setOnClickListener { askDownloadUrl() } })
        progressBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; visibility = View.GONE }
        progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply { max = 100 }
        progressText = text("Ожидание…", 12f, secondaryText)
        progressBox.addView(progressBar, LinearLayout.LayoutParams(-1,dp(8)).apply { topMargin=dp(14) })
        progressBox.addView(progressText)
        download.addView(progressBox)
        content.addView(download, LinearLayout.LayoutParams(-1,-2).apply { topMargin=dp(10) })
        val import = card()
        import.addView(text("Уже есть файл модели?", 15f, primaryText, true))
        import.addView(text("Старая byte-модель: один файл .ckpt (256 байт-токенов).", 12f, secondaryText).apply { setPadding(0,dp(4),0,dp(10)) })
        import.addView(pill("Импортировать старую .ckpt").apply { setOnClickListener { chooseModel() } })
        import.addView(text("Новая BPE-модель: сначала выбери checkpoint .ckpt, затем соответствующий словарь .bpe из того же запуска обучения.", 12f, secondaryText).apply { setPadding(0,dp(12),0,dp(8)) })
        import.addView(pill("Импортировать BPE-модель 8K / 16K", true).apply { setOnClickListener { chooseBpeCheckpoint() } })
        content.addView(import, LinearLayout.LayoutParams(-1,-2).apply { topMargin=dp(10) })
        content.addView(pill("Библиотека памяти").apply { setOnClickListener { showLibrary() } }, LinearLayout.LayoutParams(-2,-2).apply { topMargin=dp(12) })
        content.addView(pill("Назад в чат").apply { setOnClickListener { showChat() } }, LinearLayout.LayoutParams(-2,-2).apply { topMargin=dp(8) })
        setContentView(root)
    }

    private fun askDownloadUrl() {
        if (downloading) { toast("Загрузка уже выполняется"); return }
        val field = EditText(this).apply {
            hint = "https://…/queen-model.ckpt"; setTextColor(primaryText); setHintTextColor(secondaryText)
            setPadding(dp(12),dp(10),dp(12),dp(10)); background = rounded(panel2,14)
        }
        val wrap = LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setPadding(dp(20),dp(8),dp(20),0) }
        wrap.addView(text("Вставь прямую ссылку на файл модели QUEEN. Сейчас в проекте ещё нет опубликованного официального файла на 16 ГБ — я не буду подставлять выдуманную ссылку.", 13f, secondaryText))
        wrap.addView(field, LinearLayout.LayoutParams(-1,-2).apply { topMargin=dp(12) })
        AlertDialog.Builder(this).setTitle("Источник модели").setView(wrap)
            .setNegativeButton("Отмена",null)
            .setPositiveButton("Начать загрузку") { _,_ ->
                val url = field.text.toString().trim()
                if (url.startsWith("https://")) downloadModel(url) else toast("Нужна прямая HTTPS-ссылка на файл")
            }.show()
    }

    private fun downloadModel(address: String) {
        downloading = true
        progressBox.visibility = View.VISIBLE; progressBar.progress = 0; progressText.text = "Подключение…"
        worker.execute {
            val target = File(filesDir, modelName)
            val part = File(filesDir, "$modelName.part")
            var connection: HttpURLConnection? = null
            try {
                var offset = if (part.exists()) part.length() else 0L
                connection = (URL(address).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 20000; readTimeout = 30000; instanceFollowRedirects = true
                    if (offset > 0) setRequestProperty("Range", "bytes=$offset-")
                    connect()
                }
                if (offset > 0 && connection.responseCode != HttpURLConnection.HTTP_PARTIAL) {
                    offset = 0L; part.delete()
                }
                check(connection.responseCode in 200..299) { "HTTP ${connection.responseCode}" }
                val total = connection.getHeaderFieldLong("Content-Length", -1L).let { if (it > 0) it + offset else -1L }
                val start = System.currentTimeMillis()
                connection.inputStream.use { input ->
                    part.outputStream().buffered().use { output ->
                        val buffer = ByteArray(256 * 1024); var count: Int; var done = offset
                        while (input.read(buffer).also { count = it } >= 0) {
                            if (count == 0) continue
                            output.write(buffer,0,count); done += count
                            val elapsed = max(1L,System.currentTimeMillis()-start)
                            val speed = done-offset
                            val pct = if (total > 0) ((done*100)/total).toInt().coerceIn(0,100) else -1
                            val remaining = if (total > done && speed > 0) ((total-done)*elapsed/speed/1000).toInt() else -1
                            mainHandler.post {
                                if (pct >= 0) progressBar.progress = pct
                                progressText.text = "${if(pct>=0) "$pct%" else "Загрузка"} · ${formatBytes(done)} из ${if(total>0) formatBytes(total) else "?"} · ${formatBytes(speed*1000/elapsed)}/с · ${if(remaining>=0) "≈ ${remaining/60} мин ${remaining%60} сек" else "считаем время"}"
                            }
                        }
                    }
                }
                check(part.length() > 0) { "Скачан пустой файл" }
                if (target.exists()) target.delete()
                check(part.renameTo(target)) { "Не удалось сохранить модель" }
                val result = nativeLoadModel(target.absolutePath)
                mainHandler.post {
                    downloading = false
                    progressBar.progress = 100
                    progressText.text = "100% · загрузка завершена"
                    status.text = result
                    toast(if(nativeHasModel()) "Модель скачана и загружена" else result)
                }
            } catch (e: Exception) {
                mainHandler.post { downloading = false; progressText.text = "Ошибка: ${e.message}. Частичный файл сохранён для продолжения." }
            } finally { connection?.disconnect() }
        }
    }
    private fun formatBytes(n: Long): String = when {
        n >= 1024L*1024*1024 -> String.format("%.2f ГБ",n/1024.0/1024/1024)
        n >= 1024L*1024 -> String.format("%.1f МБ",n/1024.0/1024)
        n >= 1024 -> String.format("%.0f КБ",n/1024.0)
        else -> "$n Б"
    }

    private fun showLibrary() {
        page("Библиотека", "Файлы и память приложения")
        val summary = card()
        val files = libraryDir.listFiles()?.sortedByDescending { it.lastModified() } ?: emptyList()
        val model = File(filesDir, modelName)
        summary.addView(text("ПАМЯТЬ QUEEN", 11f, secondaryText, true))
        summary.addView(text(if(model.exists()) "Модель · ${formatBytes(model.length())}" else "Модель пока не установлена", 14f, primaryText, true).apply { setPadding(0,dp(6),0,dp(4)) })
        summary.addView(text("Файлов в библиотеке: ${files.size}", 12f, secondaryText))
        content.addView(summary)
        content.addView(text("ФАЙЛЫ", 11f, secondaryText, true).apply { setPadding(dp(4),dp(16),0,dp(8)) })
        if (files.isEmpty()) content.addView(card().apply { addView(text("Пока пусто. Прикреплённые фотографии появятся здесь.",13f,secondaryText)) })
        files.forEach { file ->
            val item = card()
            val r = row()
            val name = LinearLayout(this).apply { orientation=LinearLayout.VERTICAL }
            name.addView(text(file.name,14f,primaryText,true))
            name.addView(text(formatBytes(file.length()),11f,secondaryText))
            r.addView(name,LinearLayout.LayoutParams(0,-2,1f))
            r.addView(pill("Удалить").apply { setOnClickListener {
                AlertDialog.Builder(this@MainActivity).setMessage("Удалить ${file.name}?").setNegativeButton("Нет",null)
                    .setPositiveButton("Удалить") { _,_ -> file.delete(); showLibrary() }.show()
            } })
            item.addView(r); content.addView(item,LinearLayout.LayoutParams(-1,-2).apply { bottomMargin=dp(8) })
        }
        content.addView(pill("Назад в чат").apply { setOnClickListener { showChat() } },LinearLayout.LayoutParams(-2,-2).apply { topMargin=dp(12) })
        setContentView(root)
    }
    private fun toast(value: String) = Toast.makeText(this,value,Toast.LENGTH_LONG).show()
    override fun onDestroy() { worker.shutdownNow(); super.onDestroy() }
}
