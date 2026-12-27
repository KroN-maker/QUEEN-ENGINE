package ai.kronix.app

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.content.Context
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File

class MainActivity : Activity() {
    private lateinit var status: TextView
    private lateinit var messages: LinearLayout
    private lateinit var input: EditText
    private lateinit var scroll: ScrollView
    private val blue = Color.rgb(94, 125, 255)
    private val background = Color.rgb(12, 16, 29)
    private val panel = Color.rgb(23, 30, 49)

    private external fun nativeLoadModel(path: String): String
    private external fun nativeGenerate(prompt: String, maxTokens: Int): String
    private external fun nativeHasModel(): Boolean

    companion object {
        private const val PICK_MODEL = 41
        init { System.loadLibrary("kronix_jni") }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = background
        window.navigationBarColor = background
        window.decorView.systemUiVisibility = 0
        buildUi()
        val saved = File(filesDir, "queen-model.ckpt")
        if (saved.exists()) {
            status.text = nativeLoadModel(saved.absolutePath)
        } else {
            status.text = "Модель не загружена · выберите checkpoint .ckpt"
        }
    }

    private fun rounded(color: Int, radius: Float = 22f): GradientDrawable =
        GradientDrawable().apply { setColor(color); cornerRadius = radius }

    private fun text(value: String, size: Float, color: Int, bold: Boolean = false): TextView =
        TextView(this).apply {
            text = value
            textSize = size
            setTextColor(color)
            if (bold) setTypeface(typeface, Typeface.BOLD)
        }

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(18, 18, 18, 12)
            setBackgroundColor(background)
        }
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(panel, 26f)
            setPadding(18, 16, 18, 16)
        }
        header.addView(text("KRONIX", 25f, Color.WHITE, true))
        header.addView(text("Собственный интеллект · движок QUEEN", 13f, Color.LTGRAY))
        status = text("Подготовка движка...", 12f, Color.rgb(170, 190, 220))
        status.setPadding(0, 12, 0, 0)
        header.addView(status)
        root.addView(header, LinearLayout.LayoutParams(-1, -2))

        val load = Button(this).apply {
            text = "Загрузить модель QUEEN (.ckpt)"
            setTextColor(Color.WHITE)
            background = rounded(blue, 18f)
            setOnClickListener { chooseModel() }
        }
        val loadParams = LinearLayout.LayoutParams(-1, 54).apply { topMargin = 12 }
        root.addView(load, loadParams)

        val warning = text(
            "Важно: приложение уже связано с нашим C++ Transformer. Пока веса не обучены на большом корпусе, ответы будут экспериментальными.",
            12f, Color.rgb(205, 178, 120)
        )
        warning.setPadding(4, 12, 4, 10)
        root.addView(warning)

        scroll = ScrollView(this).apply {
            isFillViewport = true
            clipToPadding = false
        }
        messages = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, 6, 0, 12)
        }
        scroll.addView(messages)
        root.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        addMessage("KRONIX", "Привет! Я KRONIX. Загрузи файл весов QUEEN, чтобы проверить генерацию.", false)

        val composer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        input = EditText(this).apply {
            hint = "Напиши сообщение..."
            setHintTextColor(Color.GRAY)
            setTextColor(Color.WHITE)
            textSize = 15f
            singleLine = false
            maxLines = 4
            setPadding(14, 8, 14, 8)
            background = rounded(panel, 18f)
        }
        composer.addView(input, LinearLayout.LayoutParams(0, 54, 1f))
        val send = Button(this).apply {
            text = "➤"
            textSize = 20f
            setTextColor(Color.WHITE)
            background = rounded(blue, 18f)
            setOnClickListener { sendMessage() }
        }
        val sendParams = LinearLayout.LayoutParams(58, 54).apply { leftMargin = 8 }
        composer.addView(send, sendParams)
        val composerParams = LinearLayout.LayoutParams(-1, -2).apply { topMargin = 8 }
        root.addView(composer, composerParams)
        setContentView(root)
    }

    private fun addMessage(author: String, body: String, fromUser: Boolean) {
        val bubble = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(14, 11, 14, 11)
            background = rounded(if (fromUser) Color.rgb(48, 69, 132) else panel, 20f)
        }
        bubble.addView(text(author, 11f, if (fromUser) Color.rgb(205, 218, 255) else blue, true))
        val bodyText = text(body, 15f, Color.WHITE)
        bodyText.setPadding(0, 4, 0, 0)
        bubble.addView(bodyText)
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = if (fromUser) Gravity.END else Gravity.START
            setPadding(0, 5, 0, 5)
            addView(bubble, LinearLayout.LayoutParams(-2, -2).apply { width = (resources.displayMetrics.widthPixels * 0.78f).toInt() })
        }
        messages.addView(row)
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun sendMessage() {
        val prompt = input.text.toString().trim()
        if (prompt.isEmpty()) return
        input.setText("")
        (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(input.windowToken, 0)
        addMessage("ТЫ", prompt, true)
        val answer = if (nativeHasModel()) nativeGenerate(prompt, 96)
                     else "Сначала загрузите собственный checkpoint QUEEN (.ckpt). Сейчас приложение не использует сторонние ИИ."
        addMessage("KRONIX · QUEEN", answer, false)
    }

    private fun chooseModel() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(intent, PICK_MODEL)
    }

    @Deprecated("Legacy result callback is retained for compatibility with the minimal no-dependency app.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != PICK_MODEL || resultCode != Activity.RESULT_OK) return
        val uri: Uri = data?.data ?: return
        try {
            val destination = File(filesDir, "queen-model.ckpt")
            val sourceStream = contentResolver.openInputStream(uri)
                ?: error("Не удалось открыть выбранный файл.")
            sourceStream.use { source ->
                destination.outputStream().use { target -> source.copyTo(target) }
            }
            status.text = nativeLoadModel(destination.absolutePath)
            addMessage("СИСТЕМА", status.text.toString(), false)
        } catch (error: Exception) {
            status.text = "Ошибка копирования модели: ${error.message}"
        }
    }
}
