package com.pad7.desktopkeeper

import android.app.Activity
import android.os.Bundle
import android.view.Gravity
import android.view.WindowManager

/**
 * Invisible keepalive task. It has no UI, takes no input, draws no background,
 * and is laid out as a 1dp dot in the corner. Its only job is to remain a
 * visible freeform task so WM Shell does not exit desktop mode when the last
 * user app closes. The official Ctrl+Window+Up exit shortcut is untouched.
 */
class KeeperActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        setTheme(android.R.style.Theme_Translucent_NoTitleBar)
        super.onCreate(savedInstanceState)

        window.setBackgroundDrawable(null)
        window.setDimAmount(0f)
        window.setLayout(1, 1)
        window.setGravity(Gravity.TOP or Gravity.START)
        window.addFlags(
            WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS
        )
    }
}
