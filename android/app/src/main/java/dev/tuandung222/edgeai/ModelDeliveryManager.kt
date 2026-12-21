package dev.tuandung222.edgeai

import java.io.File
import java.io.InputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

/**
 * Stages model artifacts safely before memory-mapping (mmap):
 * 1. Validate expected SHA-256 hex digest format.
 * 2. Stream into a unique temp sibling file and flush/fsync to storage.
 * 3. Verify SHA-256 matches bundle_manifest.json.
 * 4. Atomically move into place (falling back to REPLACE_EXISTING if FUSE forbids ATOMIC_MOVE).
 */
object ModelDeliveryManager {

    private val sha256Regex = Regex("^[0-9a-fA-F]{64}$")

    fun installVerifiedArtifact(
        source: InputStream,
        targetFile: File,
        expectedSha256Hex: String,
    ): File {
        require(sha256Regex.matches(expectedSha256Hex)) {
            "expectedSha256Hex must be a 64-character hex string"
        }
        val parent = requireNotNull(targetFile.parentFile) { "Target must have a parent dir" }
        parent.mkdirs()
        val tempPath = Files.createTempFile(parent.toPath(), ".${targetFile.name}.", ".tmp")
        val tempFile = tempPath.toFile()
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

            try {
                Files.move(
                    tempPath,
                    targetFile.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tempPath, targetFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
            return targetFile
        } catch (ex: Exception) {
            tempFile.delete()
            throw ex
        }
    }
}
