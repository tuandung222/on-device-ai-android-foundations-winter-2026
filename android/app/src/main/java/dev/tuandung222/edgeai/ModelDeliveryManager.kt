package dev.tuandung222.edgeai

import java.io.File
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

/**
 * Downloads or stages model artifacts safely before memory-mapping (mmap):
 * 1. Stream into a temporary sibling file.
 * 2. Verify SHA-256 against the signed bundle_manifest.json digest.
 * 3. Atomically move into place so interrupted writes never corrupt mmap weights.
 */
object ModelDeliveryManager {

    fun installVerifiedArtifact(
        source: InputStream,
        targetFile: File,
        expectedSha256Hex: String,
    ): File {
        val parent = requireNotNull(targetFile.parentFile) { "Target must have a parent dir" }
        parent.mkdirs()
        val tempFile = File(parent, ".${targetFile.name}.tmp")
        val digest = MessageDigest.getInstance("SHA-256")

        try {
            source.use { input ->
                tempFile.outputStream().use { output ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        val read = input.read(buffer)
                        if (read < 0) break
                        digest.update(buffer, 0, read)
                        output.write(buffer, 0, read)
                    }
                    output.fd.sync()
                }
            }

            val actualHex = digest.digest().joinToString("") { "%02x".format(it) }
            if (!actualHex.equals(expectedSha256Hex, ignoreCase = true)) {
                tempFile.delete()
                throw SecurityException(
                    "SHA-256 mismatch for ${targetFile.name}: expected=$expectedSha256Hex actual=$actualHex"
                )
            }

            Files.move(
                tempFile.toPath(),
                targetFile.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE,
            )
            return targetFile
        } catch (ex: Exception) {
            tempFile.delete()
            throw ex
        }
    }
}
