package dev.tuandung222.edgeai

import android.app.Application
import android.content.ComponentCallbacks2
import android.content.res.Configuration
import android.os.Build
import android.os.PowerManager
import java.util.concurrent.atomic.AtomicBoolean

data class RuntimePolicy(
    val maxThreads: Int,
    val maxNewTokens: Int,
    val route: String,
)

/**
 * Coordinates graceful degradation under thermal throttling and Android 14+ memory pressure.
 *
 * NOTE (API 34+): TRIM_MEMORY_RUNNING_* levels are deprecated and no longer dispatched by the OS.
 * Never unload the model on TRIM_MEMORY_UI_HIDDEN (20) — that fires on every brief app switch.
 */
class ThermalMemoryGuard(
    private val application: Application,
    private val powerManager: PowerManager,
    private val onPolicyChanged: (RuntimePolicy) -> Unit,
    private val onUnloadModelRequested: () -> Unit,
) : ComponentCallbacks2 {

    private val registered = AtomicBoolean(false)

    private val thermalListener = PowerManager.OnThermalStatusChangedListener { status ->
        onPolicyChanged(mapThermalStatus(status))
        if (status >= PowerManager.THERMAL_STATUS_CRITICAL) {
            onUnloadModelRequested()
        }
    }

    fun register() {
        if (!registered.compareAndSet(false, true)) return
        application.registerComponentCallbacks(this)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            powerManager.addThermalStatusListener(thermalListener)
            val current = powerManager.currentThermalStatus
            onPolicyChanged(mapThermalStatus(current))
            if (current >= PowerManager.THERMAL_STATUS_CRITICAL) {
                onUnloadModelRequested()
            }
        }
    }

    fun unregister() {
        if (!registered.compareAndSet(true, false)) return
        application.unregisterComponentCallbacks(this)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            powerManager.removeThermalStatusListener(thermalListener)
        }
    }

    override fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND) {
            onUnloadModelRequested()
            return
        }
        // Pre-Android 14 legacy running-state critical callback (API 26..33 only).
        @Suppress("DEPRECATION")
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE &&
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL
        ) {
            onUnloadModelRequested()
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) = Unit

    @Deprecated("Deprecated in Android API; forwarded to background trim handling.")
    override fun onLowMemory() {
        onUnloadModelRequested()
    }

    companion object {
        fun mapThermalStatus(status: Int): RuntimePolicy = when {
            status <= PowerManager.THERMAL_STATUS_LIGHT ->
                RuntimePolicy(maxThreads = 4, maxNewTokens = 256, route = "on_device_full")
            status == PowerManager.THERMAL_STATUS_MODERATE ->
                RuntimePolicy(maxThreads = 2, maxNewTokens = 160, route = "on_device_throttled")
            status == PowerManager.THERMAL_STATUS_SEVERE ->
                RuntimePolicy(maxThreads = 1, maxNewTokens = 96, route = "on_device_minimal_or_cloud")
            else ->
                RuntimePolicy(maxThreads = 0, maxNewTokens = 0, route = "unload_and_cloud_fallback")
        }
    }
}
