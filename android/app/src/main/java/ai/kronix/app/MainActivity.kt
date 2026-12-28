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
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private lateinit var root: LinearLayout
    private lateinit var messages: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var importButton: TextView
    private val worker = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val bg = Color.rgb(18, 19, 22)
    private val panel = Color.rgb(29, 31, 36)
    private val accent = Color.rgb(16, 163, 127)
    private val primaryText = Color.rgb(238, 239, 242)
    private val secondaryText = Color.rgb(160, 164, 173)

    private external fun nativeLoadModel(path: String): String
    private external fun nativeGenerate(prompt: String, maxTokens: Int): String
    private external fun nativeHasModel(): Boolean

    companion object {
        private const val PICK_MODEL = 41
        private const val MODEL_ASSET = "queen-model.ckpt"
        private const val PREFS = "kronix_offline"
        private const val HISTORY = "chat_history"
        init { System.loadLibrary("kronix_jni") }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = bg
        window.navigationBarColor = bg
        buildUi()
        val saved = File(filesDir, MODEL_ASSET)
        if (saved.exists()) {
            status.text = nativeLoadModel(saved.absolutePath)
            if (nativeHasModel()) addMessage("QUEEN", "Я загружена локально. Интернет мне не нужен.", false, false)
        } else {
            status.text = "Модель не установлена · импортируйте .ckpt"
            addMessage("KRONIX", "Добро пожаловать! Для автономной работы импортируйте файл обученной модели QUEEN (.ckpt). После установки модель останется на телефоне.", false, false)
        }
        restoreHistory()
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()

    private fun rounded(color: Int, radius: Float = 18f): GradientDrawable =
        GradientDrawable().apply { setColor(color); cornerRadius = dp(radius.toInt()).toFloat() }

    private fun label(value: String, size: Float, color: Int, bold: Boolean = false) =
        TextView(this).apply {
            text = value
            textSize = size
            setTextColor(color)
            if (bold) setTypeface(typeface, Typeface.BOLD)
        }

    private fun action(value: String, filled: Boolean = false) =
        label(value, 14f, if (filled) Color.WHITE else primaryText, true).apply {
            gravity = Gravity.CENTER
            setPadding(dp(13), dp(10), dp(13), dp(10))
            background = rounded(if (filled) accent else panel, 14f)
            isClickable = true
            isFocusable = true
        }

    private fun buildUi() {
        root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(bg) }
        val top = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(12))
            setBackgroundColor(panel)
        }
        val brand = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        brand.addView(label("KRONIX", 20f, primaryText, true))
        brand.addView(label("полностью автономный режим", 11f, secondaryText))
        top.addView(brand, LinearLayout.LayoutParams(0, -2, 1f))
        top.addView(action("Новый чат").apply { setOnClickListener { newChat() } })
        root.addView(top)

        val modelPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = rounded(panel, 16f)
        }
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        val info = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        info.addView(label("QUEEN · локальная модель", 14f, primaryText, true))
        status = label("Проверка модели…", 11f, secondaryText)
        info.addView(status)
        row.addView(info, LinearLayout.LayoutParams(0, -2, 1f))
        importButton = action("Импорт .ckpt", true).apply {
            textSize = 12f
            setOnClickListener { chooseModel() }
        }
        row.addView(importButton)
        modelPanel.addView(row)
        root.addView(modelPanel, LinearLayout.LayoutParams(-1, -2).apply {
            setMargins(dp(12), dp(12), dp(12), dp(4))
        })

        scroll = ScrollView(this).apply { isFillViewport = true; clipToPadding = false }
        messages = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(12), dp(12))
        }
        scroll.addView(messages)
        root.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))

        val shell = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10), dp(8), dp(10), dp(8))
            background = rounded(panel, 20f)
        }
        val composer = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.BOTTOM }
        input = EditText(this).apply {
            hint = "Напишите QUEEN…"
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
        composer.addView(action("↑", true).apply {
            textSize = 22f
            setOnClickListener { sendMessage() }
        }, LinearLayout.LayoutParams(-2, dp(44)))
        shell.addView(composer)
        shell.addView(label("Офлайн · без серверов · без сетевых запросов", 10f, secondaryText))
        root.addView(shell, LinearLayout.LayoutParams(-1, -2).apply {
            setMargins(dp(12), dp(6), dp(12), dp(10))
        })
        setContentView(root)
    }

    private fun addMessage(author: String, body: String, fromUser: Boolean, save: Boolean = true) {
        val block = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(9), dp(12), dp(9))
            background = rounded(if (fromUser) Color.rgb(35, 54, 51) else panel, 14f)
        }
        block.addView(label(author, 11f, if (fromUser) Color.rgb(91, 214, 176) else primaryText, true))
        block.addView(label(body, 15f, primaryText).apply {
            setPadding(0, dp(5), 0, 0)
            setTextIsSelectable(true)
        })
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = if (fromUser) Gravity.END else Gravity.START
            setPadding(0, dp(4), 0, dp(4))
        }
        row.addView(block, LinearLayout.LayoutParams(
            (resources.displayMetrics.widthPixels * if (fromUser) 0.86f else 0.94f).toInt(), -2
        ))
        messages.addView(row)
        if (save) saveMessage(author, body, fromUser)
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun saveMessage(author: String, body: String, fromUser: Boolean) {
        val prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val history = try { JSONArray(prefs.getString(HISTORY, "[]")) } catch (_: Exception) { JSONArray() }
        history.put(JSONObject().put("author", author).put("body", body).put("user", fromUser))
        while (history.length() > 300) history.remove(0)
        prefs.edit().putString(HISTORY, history.toString()).apply()
    }

    private fun restoreHistory() {
        val history = try {
            JSONArray(getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(HISTORY, "[]"))
        } catch (_: Exception) { JSONArray() }
        for (i in 0 until history.length()) {
            val item = history.optJSONObject(i) ?: continue
            addMessage(item.optString("author", "KRONIX"), item.optString("body"), item.optBoolean("user"), false)
        }
    }

    private fun newChat() {
        messages.removeAllViews()
        getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(HISTORY, "[]").apply()
        input.setText("")
        addMessage("KRONIX", "Новый локальный диалог начат.", false)
    }

    private fun sendMessage() {
        val prompt = input.text.toString().trim()
        if (prompt.isEmpty()) return
        input.setText("")
        (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(input.windowToken, 0)
        addMessage("ВЫ", prompt, true)
        if (!nativeHasModel()) {
            addMessage("KRONIX", "Сначала импортируйте файл обученной модели QUEEN (.ckpt).", false)
            return
        }
        addMessage("QUEEN", "Думаю…", false, false)
        val placeholder = messages.childCount - 1
        worker.execute {
            val answer = try { nativeGenerate(prompt, 96) }
            catch (e: Exception) { "Ошибка локальной генерации: ${e.message ?: "неизвестно"}" }
            mainHandler.post {
                if (placeholder in 0 until messages.childCount) messages.removeViewAt(placeholder)
                addMessage("QUEEN", answer, false)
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

    @Deprecated("Retained for Android document picker compatibility.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != PICK_MODEL || resultCode != Activity.RESULT_OK) return
        val uri: Uri = data?.data ?: return
        importButton.isEnabled = false
        worker.execute {
            try {
                val temporary = File(filesDir, "$MODEL_ASSET.part")
                val source = contentResolver.openInputStream(uri) ?: error("Не удалось открыть выбранный файл.")
                source.use { stream -> temporary.outputStream().buffered().use { stream.copyTo(it) } }
                val destination = File(filesDir, MODEL_ASSET)
                if (destination.exists()) destination.delete()
                check(temporary.renameTo(destination)) { "Не удалось сохранить модель во внутреннюю память." }
                val result = nativeLoadModel(destination.absolutePath)
                mainHandler.post {
                    status.text = result
                    addMessage("СИСТЕМА", if (nativeHasModel()) "QUEEN установлена и работает локально." else result, false)
                    importButton.isEnabled = true
                }
            } catch (e: Exception) {
                mainHandler.post {
                    status.text = "Ошибка импорта: ${e.message}"
                    importButton.isEnabled = true
                }
            }
        }
    }

    override fun onDestroy() {
        worker.shutdownNow()
        super.onDestroy()
    }
}
