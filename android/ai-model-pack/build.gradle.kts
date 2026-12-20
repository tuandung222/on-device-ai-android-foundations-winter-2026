plugins {
    id("com.android.asset-pack")
}

assetPack {
    packName.set("ai-model-pack")
    dynamicDelivery {
        // Individual AI packs support up to 1.5 GB compressed; keep base app small.
        deliveryType.set("on-demand")
    }
}
