plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.pad7.npuchat"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.pad7.npuchat"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }

    // Signing is configured ONLY from the environment:
    //   KS_PASS        password for the store below (required when a
    //                  keystore file is present; there is NO default or
    //                  hardcoded fallback password in this repo)
    //   KS_ALIAS       key alias (default "npu")
    //   keystore.jks   your stable signing key, next to this file
    //                  (git-ignored; never commit it, never upload it as a
    //                  release asset — see .github/workflows/main.yml).
    // Without both KS_PASS and keystore.jks the build falls back to the
    // standard Android debug signing, which is installable for testing
    // but will not update an existing release-signed install.
    signingConfigs {
        create("stable") {
            val ksFile = file("keystore.jks")
            val ksPass = System.getenv("KS_PASS")
            if (ksFile.exists() && !ksPass.isNullOrEmpty()) {
                storeFile = ksFile
                storePassword = ksPass
                keyAlias = System.getenv("KS_ALIAS") ?: "npu"
                keyPassword = ksPass
            }
        }
    }
    buildTypes {
        // Only attach the stable config when one was actually configured
        // above; otherwise debug keeps AGP's default debug signing and
        // release builds unsigned (fail loudly at release time, not here).
        val stableConfigured = signingConfigs.getByName("stable").storeFile != null
        debug {
            if (stableConfigured) {
                signingConfig = signingConfigs.getByName("stable")
            }
        }
        release {
            isMinifyEnabled = false
            if (stableConfigured) {
                signingConfig = signingConfigs.getByName("stable")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    packaging {
        jniLibs { useLegacyPackaging = true }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
}
