package dev.tuandung222.edgeai

import android.content.ComponentCallbacks2
import android.content.res.Configuration
import android.os.Build
import android.os.PowerManager

data class RuntimePolicy(
    val maxThreads: Int,
    val maxNewTokens: Int,
    val route: String,
)

/**
 * Coordinates graceful degradation under thermal throttling and lmkd memory pressure.
 */
class ThermalMemoryGuard(
    private val powerManager: PowerManager,
    private val onPolicyChanged: (RuntimePolicy) -> Unit,
    private val onUnloadModelRequested: () -> Unit,
) : ComponentCallbacks2 {

    private val thermalListener = PowerManager.OnThermalStatusChangedListener { status ->
        onPolicyChanged(mapThermalStatus(status))
        if (status >= PowerManager.THERMAL_STATUS_CRITICAL) {
            onUnloadModelRequested()
        }
    }

    fun register() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            powerManager.addThermalStatusListener(thermalListener)
            onPolicyChanged(mapThermalStatus(powerManager.currentThermalStatus))
        }
    }

    fun unregister() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            powerManager.removeThermalStatusListener(thermalListener)
        }
    }

    override fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
            level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND
        ) {
            onUnloadModelRequested()
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) = Unit

    @Deprecated("Deprecated in Android API; forwarded to onTrimMemory.")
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
