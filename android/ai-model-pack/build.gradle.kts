plugins {
    id("com.android.ai-pack")
}

aiPack {
    packName = "ai-model-pack"
    dynamicDelivery {
        // Individual AI packs support up to 1.5 GB compressed; keep base app small.
        deliveryType = "on-demand"
    }
}
