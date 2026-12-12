//! Compiles the GLSL shaders in `src/shaders` to SPIR-V with `glslc`, one module per variant, and
//! writes the table `kernels.rs` that embeds them. A variant is a source with a set of defines, as
//! llama.cpp's `vulkan-shaders-gen` makes them: the element types of its operands, an element size,
//! or a subgroup path.

use std::path::{Path, PathBuf};
use std::process::Command;

// The GLSL extensions a variant's types call for (they set NEED_8BIT, NEED_16BIT and NEED_INT64).
// What a variant needs of the device is read from its compiled module instead (`capabilities`).
const EXT_8BIT: u32 = 1;
const EXT_16BIT: u32 = 2;
const EXT_INT64: u32 = 4;

// The `needs` bits of lib.rs.
const NEEDS_8BIT: u32 = 1;
const NEEDS_16BIT: u32 = 2;
const NEEDS_INT64: u32 = 4;
const NEEDS_SUBGROUP_ARITHMETIC: u32 = 8;
const NEEDS_INT8: u32 = 16;
const NEEDS_INT16: u32 = 32;
const NEEDS_FLOAT16: u32 = 64;
const NEEDS_FLOAT64: u32 = 128;
const NEEDS_SUBGROUP_BASIC: u32 = 256;
const NEEDS_SUBGROUP_EXTENDED_TYPES: u32 = 512;
const NEEDS_COOPMAT: u32 = 1024;
const NEEDS_MEMORY_MODEL: u32 = 2048;
const NEEDS_BF16: u32 = 4096;
const NEEDS_BF16_COOPMAT: u32 = 8192;

/// The typed kinds: (name, the shaders' K_ constant).
const KINDS: &[(&str, &str)] = &[
    ("f32", "K_F32"),
    ("f16", "K_F16"),
    ("bf16", "K_BF16"),
    ("u8", "K_U8"),
    ("u32", "K_U32"),
    ("i64", "K_I64"),
];

const ELEM_BITS: &[u32] = &[8, 16, 32, 64];

struct Variant {
    name: String,
    source: &'static str,
    defines: Vec<String>,
    exts: u32,
}

impl Variant {
    fn new(name: String, source: &'static str) -> Self {
        Self {
            name,
            source,
            defines: Vec::new(),
            exts: 0,
        }
    }

    fn define(mut self, d: impl Into<String>) -> Self {
        self.defines.push(d.into());
        self
    }

    fn need(mut self, exts: u32) -> Self {
        self.exts |= exts;
        self
    }
}

fn kind_needs(kind: &str) -> u32 {
    match kind {
        "u8" => EXT_8BIT,
        "f16" | "bf16" => EXT_16BIT,
        "i64" => EXT_INT64,
        _ => 0,
    }
}

fn bits_needs(bits: u32) -> u32 {
    match bits {
        8 => EXT_8BIT,
        16 => EXT_16BIT,
        _ => 0,
    }
}

fn is_int(kind: &str) -> bool {
    matches!(kind, "u8" | "u32" | "i64")
}

fn variants() -> Vec<Variant> {
    let mut v = Vec::new();
    for &bits in ELEM_BITS {
        for (name, source) in [
            ("copy", "copy.comp"),
            ("copy2d", "copy2d.comp"),
            ("fill", "fill.comp"),
        ] {
            v.push(
                Variant::new(format!("{name}_b{bits}"), source)
                    .define(format!("ELEM_BITS={bits}"))
                    .need(bits_needs(bits)),
            );
        }
        for cond in [8, 32, 64] {
            v.push(
                Variant::new(format!("where_c{cond}_b{bits}"), "where.comp")
                    .define(format!("ELEM_BITS={bits}"))
                    .define(format!("COND_BITS={cond}"))
                    .need(bits_needs(bits) | bits_needs(cond)),
            );
        }
        for ids in [8, 32, 64] {
            for (name, gather) in [("index_select", false), ("gather", true)] {
                let mut k = Variant::new(format!("{name}_i{ids}_b{bits}"), "index.comp")
                    .define(format!("ELEM_BITS={bits}"))
                    .define(format!("IDS_BITS={ids}"))
                    .need(bits_needs(bits) | bits_needs(ids));
                if gather {
                    k = k.define("GATHER");
                }
                v.push(k);
            }
        }
    }
    for &(a, ak) in KINDS {
        for &(d, dk) in KINDS {
            // A same-type integer "cast" is a copy, which the copy shaders do.
            if a == d && is_int(a) {
                continue;
            }
            v.push(
                Variant::new(format!("unary_{a}_{d}"), "unary.comp")
                    .define(format!("A_KIND={ak}"))
                    .define(format!("D_KIND={dk}"))
                    .need(kind_needs(a) | kind_needs(d)),
            );
        }
        v.push(
            Variant::new(format!("binary_{a}"), "binary.comp")
                .define(format!("A_KIND={ak}"))
                .define(format!("D_KIND={ak}"))
                .need(kind_needs(a)),
        );
        v.push(
            Variant::new(format!("cmp_{a}"), "binary.comp")
                .define(format!("A_KIND={ak}"))
                .define("D_KIND=K_U8")
                .define("CMP")
                .need(kind_needs(a) | EXT_8BIT),
        );
        v.push(
            Variant::new(format!("reduce_{a}"), "reduce.comp")
                .define(format!("A_KIND={ak}"))
                .need(kind_needs(a)),
        );
        v.push(
            Variant::new(format!("argreduce_{a}"), "reduce.comp")
                .define(format!("A_KIND={ak}"))
                .define("ARG")
                .need(kind_needs(a)),
        );
        // Subgroup arithmetic on 64-bit integers needs another extension; i64 sums take the
        // shared-memory path.
        if a != "i64" {
            v.push(
                Variant::new(format!("reduce_sg_{a}"), "reduce.comp")
                    .define(format!("A_KIND={ak}"))
                    .define("SUBGROUP")
                    .need(kind_needs(a)),
            );
        }
    }
    // f64 casts to and from f32 (model scripts make f64 scalars and tables and cast them): f64's bits converted in
    // integer arithmetic. Not to f16 or bf16, which would round twice where the CPU rounds once.
    v.push(
        Variant::new("unary_f64_f32".into(), "unary.comp")
            .define("A_KIND=K_F64")
            .define("D_KIND=K_F32")
            .need(EXT_INT64),
    );
    v.push(
        Variant::new("unary_f32_f64".into(), "unary.comp")
            .define("A_KIND=K_F32")
            .define("D_KIND=K_F64"),
    );
    // Products: the tiled one and the matrix-vector one in each float kind, and the cooperative matrix
    // one in f16 and bf16.
    for &(a, ak) in &KINDS[..3] {
        // f16 operands are read as float16_t (NATIVE_F16), which needs only 16-bit storage.
        for (name, source) in [("matmul", "matmul.comp"), ("gemv", "gemv.comp")] {
            v.push(
                Variant::new(format!("{name}_{a}"), source)
                    .define(format!("A_KIND={ak}"))
                    .define(format!("D_KIND={ak}"))
                    .define("NATIVE_F16")
                    .need(kind_needs(a)),
            );
        }
        // The ops of candle-nn's custom ops: softmax, the norms and rotary embeddings.
        for (name, define) in [
            ("softmax", "SOFTMAX"),
            ("rms_norm", "RMS_NORM"),
            ("layer_norm", "LAYER_NORM"),
        ] {
            v.push(
                Variant::new(format!("{name}_{a}"), "rows.comp")
                    .define(format!("A_KIND={ak}"))
                    .define(format!("D_KIND={ak}"))
                    .define(define)
                    .define("NATIVE_F16")
                    .need(kind_needs(a)),
            );
        }
        v.push(
            Variant::new(format!("rope_{a}"), "rope.comp")
                .define(format!("A_KIND={ak}"))
                .define(format!("D_KIND={ak}"))
                .define("NATIVE_F16")
                .need(kind_needs(a)),
        );
        if a != "f32" {
            v.push(
                Variant::new(format!("matmul_cm_{a}"), "matmul.comp")
                    .define(format!("A_KIND={ak}"))
                    .define(format!("D_KIND={ak}"))
                    .define("COOPMAT")
                    .define("NATIVE_F16")
                    .need(kind_needs(a)),
            );
        }
    }
    for k in v.iter_mut() {
        if k.exts & EXT_8BIT != 0 {
            k.defines.push("NEED_8BIT".into());
        }
        if k.exts & EXT_16BIT != 0 {
            k.defines.push("NEED_16BIT".into());
        }
        if k.exts & EXT_INT64 != 0 {
            k.defines.push("NEED_INT64".into());
        }
    }
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

const MISSING_GLSLC: &str = "\
candle-vulkan-kernels: glslc, the GLSL to SPIR-V compiler, was not found.
The Vulkan backend compiles its shaders with it when it is built. Install it:
  Debian and Ubuntu: sudo apt install glslc
  Fedora:            sudo dnf install glslc
  Arch:              sudo pacman -S shaderc
  openSUSE:          sudo zypper install shaderc
  Windows:           the LunarG Vulkan SDK (winget install KhronosGroup.VulkanSDK), which carries glslc
  elsewhere:         set GLSLC to the compiler's path";

fn glslc() -> PathBuf {
    let glslc = std::env::var_os("GLSLC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("glslc"));
    match Command::new(&glslc).arg("--version").output() {
        Ok(out) if out.status.success() => glslc,
        _ => {
            for line in MISSING_GLSLC.lines() {
                println!("cargo::error={line}");
            }
            if std::env::var_os("GLSLC").is_some() {
                println!(
                    "cargo::error=(GLSLC is set to {}, which did not run)",
                    glslc.display()
                );
            }
            std::process::exit(1);
        }
    }
}

fn compile(glslc: &Path, src_dir: &Path, out_dir: &Path, k: &Variant) -> Result<PathBuf, String> {
    let out = out_dir.join(format!("{}.spv", k.name));
    let mut cmd = Command::new(glslc);
    cmd.arg("-fshader-stage=compute")
        .arg("--target-env=vulkan1.2")
        .arg("-O")
        .arg("-I")
        .arg(src_dir);
    for d in &k.defines {
        cmd.arg(format!("-D{d}"));
    }
    cmd.arg(src_dir.join(k.source)).arg("-o").arg(&out);
    let result = cmd
        .output()
        .map_err(|e| format!("{}: running {}: {e}", k.name, glslc.display()))?;
    if !result.status.success() {
        return Err(format!(
            "{} ({} with {:?}):\n{}{}",
            k.name,
            k.source,
            k.defines,
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        ));
    }
    Ok(out)
}

/// The capabilities a SPIR-V module declares (its `OpCapability` instructions).
fn capabilities(spirv: &[u8]) -> Result<Vec<u32>, String> {
    if spirv.len() < 20 || !spirv.len().is_multiple_of(4) {
        return Err("not a SPIR-V module".into());
    }
    let words: Vec<u32> = spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words[0] != 0x0723_0203 {
        return Err("not a little-endian SPIR-V module".into());
    }
    let mut caps = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let opcode = words[i] & 0xffff;
        if count == 0 {
            return Err(format!("a zero-length instruction at word {i}"));
        }
        if i + count > words.len() {
            return Err(format!(
                "the instruction at word {i} ({count} words) runs past the module's end ({} words)",
                words.len()
            ));
        }
        // OpCapability: one operand, the capability.
        if opcode == 17 {
            if count < 2 {
                return Err(format!("an OpCapability without its operand at word {i}"));
            }
            caps.push(words[i + 1]);
        }
        i += count;
    }
    Ok(caps)
}

/// The `needs` bits for a module's capabilities. A capability not listed here stops the build, so
/// that a shader cannot come to need a device feature the backend does not check for. Subgroup
/// arithmetic on an 8-, 16- or 64-bit integer type or on f16 (GroupNonUniformArithmetic with Int8,
/// Int16, Int64 or Float16) also needs `shaderSubgroupExtendedTypes`: the module cannot say which
/// types its subgroup operations take, so a module with both is taken to need it.
fn needs_of(caps: &[u32]) -> Result<u32, String> {
    let mut needs = 0;
    for &cap in caps {
        needs |= match cap {
            1 => 0,                          // Shader
            9 => NEEDS_FLOAT16,              // Float16
            10 => NEEDS_FLOAT64,             // Float64
            11 => NEEDS_INT64,               // Int64
            22 => NEEDS_INT16,               // Int16
            39 => NEEDS_INT8,                // Int8
            61 => NEEDS_SUBGROUP_BASIC,      // GroupNonUniform
            63 => NEEDS_SUBGROUP_ARITHMETIC, // GroupNonUniformArithmetic
            4433 => NEEDS_16BIT,             // StorageBuffer16BitAccess
            4448 => NEEDS_8BIT,              // StorageBuffer8BitAccess
            5116 => NEEDS_BF16,              // BFloat16TypeKHR
            5118 => NEEDS_BF16_COOPMAT,      // BFloat16CooperativeMatrixKHR
            5345 => NEEDS_MEMORY_MODEL,      // VulkanMemoryModel
            6022 => NEEDS_COOPMAT,           // CooperativeMatrixKHR
            other => return Err(format!("the SPIR-V capability {other} has no device check")),
        };
    }
    let extended = NEEDS_INT8 | NEEDS_INT16 | NEEDS_INT64 | NEEDS_FLOAT16;
    if needs & NEEDS_SUBGROUP_ARITHMETIC != 0 && needs & extended != 0 {
        needs |= NEEDS_SUBGROUP_EXTENDED_TYPES;
    }
    Ok(needs)
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=GLSLC");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src_dir = manifest.join("src").join("shaders");
    // The whole directory: cargo reruns this when any file in it is added, removed or changed.
    println!("cargo::rerun-if-changed={}", src_dir.display());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let spv_dir = out_dir.join("spv");
    std::fs::create_dir_all(&spv_dir).unwrap();

    let glslc = glslc();
    let variants = variants();
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|j| j.parse::<usize>().ok())
        .unwrap_or(4)
        .max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<(usize, Result<PathBuf, String>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= variants.len() {
                            break;
                        }
                        done.push((i, compile(&glslc, &src_dir, &spv_dir, &variants[i])));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let mut paths = vec![PathBuf::new(); variants.len()];
    let mut errors = Vec::new();
    for (i, r) in results {
        match r {
            Ok(p) => paths[i] = p,
            Err(e) => errors.push(e),
        }
    }
    if !errors.is_empty() {
        for e in &errors {
            eprintln!("{e}");
        }
        println!(
            "cargo::error=candle-vulkan-kernels: {} shader variants failed to compile (their glslc output is above)",
            errors.len()
        );
        std::process::exit(1);
    }

    let mut table = String::from("pub(crate) static KERNELS: &[crate::Kernel] = &[\n");
    for (k, path) in variants.iter().zip(&paths) {
        let spirv = std::fs::read(path).unwrap();
        let needs = match capabilities(&spirv).and_then(|caps| needs_of(&caps)) {
            Ok(n) => n,
            Err(e) => {
                println!("cargo::error=candle-vulkan-kernels: {}: {e}", k.name);
                std::process::exit(1);
            }
        };
        table.push_str(&format!(
            "    crate::Kernel {{ name: {:?}, spirv: include_bytes!({:?}), needs: {} }},\n",
            k.name,
            path.display().to_string(),
            needs
        ));
    }
    table.push_str("];\n");
    std::fs::write(out_dir.join("kernels.rs"), table).unwrap();
}
