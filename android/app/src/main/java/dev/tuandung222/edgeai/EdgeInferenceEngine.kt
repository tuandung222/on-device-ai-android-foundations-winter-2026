package dev.tuandung222.edgeai

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

/**
 * Thread-safe native inference wrapper.
 * - Executes exclusively off the Android Main Thread using a dedicated single-thread executor.
 * - Uses DirectByteBuffer to avoid per-call JVM heap copies across JNI.
 * - Owns native session handle explicitly via AutoCloseable (JVM GC does not track native RSS).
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
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(inputFloatCount * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())
    private val outputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(outputFloatCount * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())

    init {
        System.loadLibrary("edge_ai_jni")
        handleRef.set(nativeCreateHandle(initialThreads))
    }

    fun inferAsync(input: FloatArray, onResult: (Result<FloatArray>) -> Unit) {
        require(input.size == inputFloatCount) { "Expected $inputFloatCount floats" }
        nativeExecutor.execute {
            val handle = handleRef.get()
            if (handle == 0L) {
                onResult(Result.failure(IllegalStateException("Engine already closed")))
                return@execute
            }
            inputBuffer.clear()
            inputBuffer.asFloatBuffer().put(input)
            outputBuffer.clear()

            val rc = nativeRunZeroCopy(
                handle,
                inputBuffer,
                inputFloatCount,
                outputBuffer,
                outputFloatCount,
            )
            if (rc != 0) {
                onResult(Result.failure(RuntimeException("nativeRunZeroCopy failed: rc=$rc")))
                return@execute
            }
            val out = FloatArray(outputFloatCount)
            outputBuffer.asFloatBuffer().get(out)
            onResult(Result.success(out))
        }
    }

    override fun close() {
        val handle = handleRef.getAndSet(0L)
        if (handle != 0L) {
            nativeExecutor.execute { nativeDestroyHandle(handle) }
        }
        nativeExecutor.shutdown()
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
}
