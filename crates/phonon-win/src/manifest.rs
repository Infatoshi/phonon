//! What Phonon for Windows downloads on first run, and how it proves the bytes.
//!
//! No weights and no third-party runtime ship inside the executable. Every entry
//! below is pinned: a GitHub release tag or a Hugging Face commit, plus the exact
//! SHA-256 of the file. A changed upstream file fails verification instead of
//! silently running something else.

/// One file to fetch and check.
#[derive(Debug, Clone, Copy)]
pub struct Asset {
    /// Where the file lands under the component directory.
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

/// How to unpack a downloaded archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unpack {
    /// Keep the file as it is.
    None,
    /// Expand the archive, then keep only the directory that holds the binaries.
    /// `strip_to` is the path inside the archive that becomes the component root.
    Archive { strip_to: &'static str },
}

/// A named group of files that lands in one directory.
#[derive(Debug, Clone, Copy)]
pub struct Component {
    /// Directory name under the Phonon data root.
    pub dir: &'static str,
    /// Shown to the user while it downloads.
    pub label: &'static str,
    pub assets: &'static [Asset],
    pub unpack: Unpack,
    /// The file that must exist for the component to count as installed.
    pub sentinel: &'static str,
}

impl Component {
    /// Total bytes to download for this component.
    pub fn download_bytes(&self) -> u64 {
        self.assets.iter().map(|asset| asset.bytes).sum()
    }
}

pub const SHERPA_VERSION: &str = "1.13.6";
/// Same llama.cpp as the iPhone and Android builds; b10726 did not know the refiner's `lfm3` architecture.
pub const LLAMA_BUILD: &str = "b12132";
pub const ASR_MODEL_ID: &str = "Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx";
pub const ASR_MODEL_REVISION: &str = "76fbda42bfcf7be26cca2488f8fe38ea4328f755";
/// Phonon's public refiner; the repository is the macOS constant.
pub use phonon_llm::POLISH_MODEL_ID;
/// The revision Windows and Linux fetch: the Phonon 1.1 refiner (en_v6_avg), the same commit and GGUF as
/// macOS (`phonon_llm::POLISH_MODEL_REVISION`) and Android. Their prompt has no On-screen or Before-cursor
/// line: they have neither text (`phonon_llm::refiner_prompt`).
pub const POLISH_MODEL_REVISION: &str = "90e40ad29f234f3c3e8261e2af6acd9d126bf8d8";
/// The GGUF file name inside the correction model directory.
pub const POLISH_GGUF: &str = "phonon-refiner-1.7b-Q4_K_S-e4.gguf";

/// sherpa-onnx command line tools and the ONNX Runtime they load.
#[cfg(not(target_os = "linux"))]
pub const SHERPA_RUNTIME: Component = Component {
    dir: "runtime/sherpa-onnx-1.13.6",
    label: "speech recognition runtime",
    assets: &[Asset {
        name: "sherpa-onnx-win-x64.tar.bz2",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.13.6/sherpa-onnx-v1.13.6-win-x64-shared-MD-Release-no-tts.tar.bz2",
        sha256: "071d6641efd737a1f60de48c9c4cd596f78d5b0980815e8ad3798c95785d2b26",
        bytes: 18_748_740,
    }],
    unpack: Unpack::Archive {
        strip_to: "sherpa-onnx-v1.13.6-win-x64-shared-MD-Release-no-tts",
    },
    sentinel: "bin/sherpa-onnx-offline.exe",
};

/// llama.cpp CPU build. The x64 CPU zip carries every ggml CPU backend variant,
/// so one artifact covers Sandy Bridge through Zen 4.
#[cfg(not(target_os = "linux"))]
// The Vulkan build: every CPU backend of the CPU build plus ggml-vulkan.dll, loaded
// at run time. Without a Vulkan driver that DLL does not load and the server runs on
// the CPU exactly as the CPU build did; with a discrete GPU, polish.rs offloads to it.
pub const LLAMA_RUNTIME: Component = Component {
    dir: "runtime/llama-b12132-vulkan",
    label: "correction runtime",
    assets: &[Asset {
        name: "llama-win-vulkan-x64.zip",
        url: "https://github.com/ggml-org/llama.cpp/releases/download/b12132/llama-b12132-bin-win-vulkan-x64.zip",
        sha256: "a2bbf7c46695bca2d3baa1919c64975061234dc9ea56a571f2f070704bbd5516",
        bytes: 37_678_209,
    }],
    unpack: Unpack::Archive { strip_to: "" },
    sentinel: "llama-server.exe",
};

/// Linux x86_64 tools, including the shared ONNX Runtime in `lib/`.
#[cfg(target_os = "linux")]
pub const SHERPA_RUNTIME: Component = Component {
    dir: "runtime/sherpa-onnx-1.13.6-linux-x64",
    label: "speech recognition runtime",
    assets: &[Asset {
        name: "sherpa-onnx-linux-x64.tar.bz2",
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.13.6/sherpa-onnx-v1.13.6-linux-x64-shared-no-tts.tar.bz2",
        sha256: "089c01bded9166ed53f9e433b030863f9dd5ec2ad067dca73a8ba96dca25979d",
        bytes: 24_503_640,
    }],
    unpack: Unpack::Archive {
        strip_to: "sherpa-onnx-v1.13.6-linux-x64-shared-no-tts",
    },
    sentinel: "bin/sherpa-onnx-offline",
};

/// The pinned Ubuntu Vulkan release (a tar.gz): every CPU backend of the CPU release plus
/// libggml-vulkan.so, loaded at run time. Without a Vulkan driver (libvulkan.so.1 and an ICD)
/// that library does not load and the server runs on the CPU exactly as the CPU release did.
#[cfg(target_os = "linux")]
pub const LLAMA_RUNTIME: Component = Component {
    dir: "runtime/llama-b12132-linux-vulkan-x64",
    label: "correction runtime",
    assets: &[Asset {
        name: "llama-ubuntu-vulkan-x64.tar.gz",
        url: "https://github.com/ggml-org/llama.cpp/releases/download/b12132/llama-b12132-bin-ubuntu-vulkan-x64.tar.gz",
        sha256: "ff02b3e3535b0b195d846846ff8a88175bf938a5c0415fb562a7587004756109",
        bytes: 35_887_664,
    }],
    unpack: Unpack::Archive { strip_to: "llama-b12132" },
    sentinel: "llama-server",
};

/// Parakeet TDT 0.6b v2 with Phonon's N8avg LoRA merged (trained on public speech only), exported to ONNX and
/// quantised to int8 for CPU: -0.49 WER [-0.71, -0.28] against the stock int8 export on 578 real dictation clips.
/// The encoder's weights are a separate `encoder.int8.onnx.data` beside it, which onnxruntime maps from disk.
/// Decoder, joiner and tokens are byte-identical to the stock export. The Android keyboard downloads the same files.
pub const ASR_MODEL: Component = Component {
    dir: "models/parakeet-tdt-0.6b-v2-n8avg-int8",
    label: "speech recognition model",
    assets: &[
        Asset {
            name: "encoder.int8.onnx",
            url: "https://huggingface.co/Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx/resolve/76fbda42bfcf7be26cca2488f8fe38ea4328f755/encoder.int8.onnx",
            sha256: "5c0a15da8929acd0ddd559471a201bd8ede3bbe2a7f2df6f606d68b8b73f52bb",
            bytes: 42_405_802,
        },
        Asset {
            name: "encoder.int8.onnx.data",
            url: "https://huggingface.co/Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx/resolve/76fbda42bfcf7be26cca2488f8fe38ea4328f755/encoder.int8.onnx.data",
            sha256: "f91c1c8d1c8269c9d21d4d23e7590b924243ce6036a1ff787e0e1beb515dabca",
            bytes: 609_820_416,
        },
        Asset {
            name: "decoder.int8.onnx",
            url: "https://huggingface.co/Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx/resolve/76fbda42bfcf7be26cca2488f8fe38ea4328f755/decoder.int8.onnx",
            sha256: "b6bb64963457237b900e496ee9994b59294526439fbcc1fecf705b31a15c6b4e",
            bytes: 7_257_753,
        },
        Asset {
            name: "joiner.int8.onnx",
            url: "https://huggingface.co/Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx/resolve/76fbda42bfcf7be26cca2488f8fe38ea4328f755/joiner.int8.onnx",
            sha256: "7946164367946e7f9f29a122407c3252b680dbae9a51343eb2488d057c3c43d2",
            bytes: 1_739_080,
        },
        Asset {
            name: "tokens.txt",
            url: "https://huggingface.co/Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx/resolve/76fbda42bfcf7be26cca2488f8fe38ea4328f755/tokens.txt",
            sha256: "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
            bytes: 9_384,
        },
    ],
    unpack: Unpack::None,
    sentinel: "encoder.int8.onnx",
};

/// The Phonon refiner (fine-tuned LFM3-1.7B), Q4_K_S with 4-bit embeddings and head: the same file the iPhone
/// and Android builds run.
pub const POLISH_MODEL: Component = Component {
    dir: "models/phonon-refiner-1.7b-90e40ad",
    label: "correction model",
    assets: &[Asset {
        name: POLISH_GGUF,
        url: "https://huggingface.co/Infatoshi/phonon-refiner-1.7b/resolve/90e40ad29f234f3c3e8261e2af6acd9d126bf8d8/phonon-refiner-1.7b-Q4_K_S-e4.gguf",
        sha256: "8ef78f5f5d0a052a032034365a07e4045043c9a5adb7364c1404d1f9d938258a",
        bytes: 988_453_504,
    }],
    unpack: Unpack::None,
    sentinel: POLISH_GGUF,
};

/// Everything first run must fetch, in the order it is fetched. Runtimes come
/// first because they are small: a user with a slow link sees progress quickly.
pub const ALL: &[Component] = &[SHERPA_RUNTIME, LLAMA_RUNTIME, ASR_MODEL, POLISH_MODEL];

/// Data folders of earlier versions that `fetch::ensure_all` removes once the
/// current components are in place: the stock Parakeet export (replaced by
/// N8avg), earlier refiners (replaced by the clean-room Light v2c refiner) and, on Windows,
/// the CPU-only llama.cpp runtime (replaced by the Vulkan build, which carries
/// the same CPU backends).
#[cfg(windows)]
pub const SUPERSEDED: &[&str] = &[
    "runtime/llama-b12132",
    "models/parakeet-tdt-0.6b-v2-int8",
    "models/phonon-refiner-1.7b-2b0ab74",
    "models/phonon-refiner-1.7b-f5e269a",
    "models/phonon-refiner-1.7b-2a2f6ef",
];
#[cfg(not(windows))]
pub const SUPERSEDED: &[&str] = &[
    "runtime/llama-b12132-linux-x64",
    "models/parakeet-tdt-0.6b-v2-int8",
    "models/phonon-refiner-1.7b-2b0ab74",
    "models/phonon-refiner-1.7b-f5e269a",
    "models/phonon-refiner-1.7b-2a2f6ef",
];

/// Total first-run download in bytes.
pub fn total_bytes() -> u64 {
    ALL.iter().map(|c| c.download_bytes()).sum()
}

/// A human-sized description of a byte count.
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A typo in a hash is not caught by any test that runs offline, but a hash
    /// of the wrong length or the wrong alphabet is.
    #[test]
    fn every_hash_is_a_sha256() {
        for component in ALL {
            for asset in component.assets {
                assert_eq!(
                    asset.sha256.len(),
                    64,
                    "{}/{} hash is not 64 hex characters",
                    component.dir,
                    asset.name
                );
                assert!(
                    asset.sha256.chars().all(|c| c.is_ascii_hexdigit()),
                    "{}/{} hash is not hex",
                    component.dir,
                    asset.name
                );
                assert!(
                    asset.sha256.chars().all(|c| !c.is_ascii_uppercase()),
                    "{}/{} hash must be lowercase",
                    component.dir,
                    asset.name
                );
            }
        }
    }

    /// Every URL must name the pinned revision or tag. An unpinned URL would let
    /// an upstream re-upload change what a user runs.
    /// The refiner URL is a literal (const strings cannot be concatenated); it must name the shared constants.
    #[test]
    fn the_refiner_url_matches_the_shared_pin() {
        let url = POLISH_MODEL.assets[0].url;
        assert!(
            url.contains(&format!(
                "/{POLISH_MODEL_ID}/resolve/{POLISH_MODEL_REVISION}/{POLISH_GGUF}"
            )),
            "{url}"
        );
    }

    #[test]
    fn every_url_is_pinned() {
        for component in ALL {
            for asset in component.assets {
                let pinned = asset.url.contains(ASR_MODEL_REVISION)
                    || asset.url.contains(POLISH_MODEL_REVISION)
                    || asset.url.contains(&format!("/v{SHERPA_VERSION}/"))
                    || asset.url.contains(&format!("/{LLAMA_BUILD}/"));
                assert!(pinned, "{} is not pinned to a revision", asset.url);
                assert!(
                    asset.url.starts_with("https://"),
                    "{} is not https",
                    asset.url
                );
                assert!(asset.bytes > 0, "{} has no recorded size", asset.url);
            }
        }
    }

    #[test]
    fn component_directories_are_distinct() {
        let mut seen = Vec::new();
        for component in ALL {
            assert!(!seen.contains(&component.dir), "{} repeats", component.dir);
            seen.push(component.dir);
        }
    }

    /// The README and the website quote this number. Keep it honest.
    #[test]
    fn first_run_download_is_about_one_point_six_gigabytes() {
        let total = total_bytes();
        assert!(
            (1_500_000_000..1_800_000_000).contains(&total),
            "first-run download is {}, update the documented figure",
            human_bytes(total)
        );
    }

    #[test]
    fn human_bytes_reads_naturally() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1024), "1.0 KB");
        assert_eq!(human_bytes(18_367_585), "17.5 MB");
        assert_eq!(human_bytes(3_349_516_256), "3.1 GB");
    }
}
