package dev.tuandung222.edgeai

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/**
 * Thread-safe native inference wrapper.
 * - Executes off the Android Main Thread using a dedicated single-thread executor.
 * - Uses DirectByteBuffer so C++ reads/writes across JNI without pinning JVM arrays.
 * - Owns native session handle explicitly via AutoCloseable (JVM GC does not track native RSS).
 * - NOTE: `onResult` runs on the inference thread; dispatch UI updates via main Handler/Coroutine.
 */
class EdgeInferenceEngine(
    initialThreads: Int = 2,
    private val inputFloatCount: Int = 64,
    private val outputFloatCount: Int = 8,
) : AutoCloseable {

    private val nativeExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "edge-ai-inference").apply { isDaemon = true }
    }

    private val handleRef = AtomicLong(0L)
    private val inputBuffer: ByteBuffer
    private val outputBuffer: ByteBuffer

    init {
        require(inputFloatCount > 0 && outputFloatCount > 0) {
            "Buffer counts must be positive"
        }
        val inBytes = Math.multiplyExact(inputFloatCount, Float.SIZE_BYTES)
        val outBytes = Math.multiplyExact(outputFloatCount, Float.SIZE_BYTES)
        // Always match native ARM64 endianness (JVM default ByteBuffer order is BIG_ENDIAN).
        inputBuffer = ByteBuffer.allocateDirect(inBytes).order(ByteOrder.nativeOrder())
        outputBuffer = ByteBuffer.allocateDirect(outBytes).order(ByteOrder.nativeOrder())

        val created = nativeCreateHandle(initialThreads)
        check(created != 0L) { "nativeCreateHandle failed (out of native memory)" }
        handleRef.set(created)
    }

    fun inferAsync(input: FloatArray, onResult: (Result<FloatArray>) -> Unit) {
        require(input.size == inputFloatCount) { "Expected $inputFloatCount floats" }
        // Defensive copy so caller mutations before executor runs cannot race.
        val inputCopy = input.copyOf()
        if (handleRef.get() == 0L) {
            safeInvoke(onResult, Result.failure(IllegalStateException("Engine already closed")))
            return
        }
        try {
            nativeExecutor.execute {
                val handle = handleRef.get()
                if (handle == 0L) {
                    safeInvoke(
                        onResult,
                        Result.failure(IllegalStateException("Engine already closed")),
                    )
                    return@execute
                }
                inputBuffer.clear()
                inputBuffer.asFloatBuffer().put(inputCopy)
                outputBuffer.clear()

                val rc = nativeRunZeroCopy(
                    handle,
                    inputBuffer,
                    inputFloatCount,
                    outputBuffer,
                    outputFloatCount,
                )
                if (rc != 0) {
                    safeInvoke(
                        onResult,
                        Result.failure(RuntimeException("nativeRunZeroCopy failed: rc=$rc")),
                    )
                    return@execute
                }
                val out = FloatArray(outputFloatCount)
                outputBuffer.asFloatBuffer().get(out)
                safeInvoke(onResult, Result.success(out))
            }
        } catch (ex: RejectedExecutionException) {
            safeInvoke(onResult, Result.failure(ex))
        }
    }

    override fun close() {
        val handle = handleRef.getAndSet(0L)
        if (handle != 0L) {
            try {
                nativeExecutor.execute { nativeDestroyHandle(handle) }
            } catch (_: RejectedExecutionException) {
                nativeDestroyHandle(handle)
            }
        }
        nativeExecutor.shutdown()
        try {
            nativeExecutor.awaitTermination(2, TimeUnit.SECONDS)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
    }

    private fun safeInvoke(
        callback: (Result<FloatArray>) -> Unit,
        result: Result<FloatArray>,
    ) {
        runCatching { callback(result) }
    }

    private external fun nativeCreateHandle(numThreads: Int): Long
    private external fun nativeRunZeroCopy(
        handle: Long,
        inputDirectBuf: ByteBuffer,
        inputFloatCount: Int,
        outputDirectBuf: ByteBuffer,
        outputFloatCount: Int,
    ): Int
    private external fun nativeDestroyHandle(handle: Long)

    companion object {
        init {
            System.loadLibrary("edge_ai_jni")
        }
    }
}
