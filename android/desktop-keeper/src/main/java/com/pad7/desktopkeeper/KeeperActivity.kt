package com.pad7.desktopkeeper

import android.app.Activity
import android.os.Bundle
import android.view.WindowManager

/**
 * Invisible keepalive task. It has no UI, takes no input, and never draws.
 * Its only job is to remain a visible freeform task so WM Shell does not
 * remove the desktop wallpaper (which would exit desktop mode) when the
 * user closes every normal app. The user's official exit shortcut still
 * works because we do not intercept or re-enter anything.
 */
class KeeperActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(
            WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
        )
        window.setDimAmount(0f)
    }
}
