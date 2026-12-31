# Khymics

Khymics is a native IL2CPP decompiler written in Rust. It reads IL2CPP binaries and `global-metadata.dat`, recovers methods and types, and emits compilable C# projects. It supports ARM64 (AArch64), ARM32 (AArch32), and x64 (System V and Windows x64) targets.

This repository is a Rust port of the `Khymics-new` C# decompiler.

## Workspace

| Crate | Responsibility |
| --- | --- |
| `crates/khymics-core` | Shared IR, models, diagnostics, and target ABI types |
| `crates/khymics-frontend` | Binary/metadata loading, ARM64/ARM32/x64 decoders and lifters, SSA, profiles |
| `crates/khymics-passes` | Semantic lowering, data-flow/fact passes, CFG and structuring passes |
| `crates/khymics-cst` | C# syntax tree and token utilities |
| `crates/khymics-emit` | C# emission and formatting |
| `crates/khymics-pipeline` | Decompiler session, analysis pipeline, export orchestration |
| `crates/khymics-cli` | `khymics` command-line interface |

Runtime profiles for Unity/IL2CPP versions are bundled under `assets/profiles/`. The loader auto-selects a compatible profile from the binary and metadata, or accepts an explicit profile file.

## Build

Requirements: Rust (edition 2024 toolchain), a C/C++ linker for dependencies, and Windows or Linux.

```bash
# Fast development build
cargo build

# Faster-running iteration build
cargo build --profile measure

# Optimized release build (fat LTO, single codegen unit; slow to link)
cargo build --release
```

The CLI binary is written to `target/<profile>/khymics.exe` on Windows or `target/<profile>/khymics` on Linux.

## Usage

Run `khymics --help` or `khymics <command> --help` for the full command reference.

### Export a game or container

```bash
khymics export game.apk out
khymics export game.apk out all auto
khymics export game.xapk out
```

APK, AAB, XAPK, ZIP, and unpacked game directories are detected automatically. The exporter locates the IL2CPP binary and metadata, selects a runtime profile, and writes the decompiled C# project to `out`.

### Export a raw binary and metadata

```bash
khymics export libil2cpp.so global-metadata.dat out Assembly-CSharp.dll auto
khymics export libil2cpp.so global-metadata.dat out Assembly-CSharp.dll 6000.2.15.profile.json
khymics export libil2cpp.so global-metadata.dat out Assembly-CSharp.dll auto CharacterMotor
```

The final argument can be a type filter, so a single class or namespace can be exported quickly.

### Export with a script dump

```bash
khymics export libil2cpp.so global-metadata.dat script.json out Assembly-CSharp.dll 6000.2.15.profile.json
```

### Windows PE binaries

`GameAssembly.dll` is accepted directly alongside `global-metadata.dat`:

```bash
khymics export GameAssembly.dll global-metadata.dat out Assembly-CSharp.dll auto
```

PE32+ images are mapped at their preferred image base, PE base relocations are converted into relocation entries, and `.pdata` runtime-function entries provide method boundaries. Windows x64 uses the Microsoft x64 calling convention.

### Diagnostic commands

```bash
khymics disasm libil2cpp.so 0x123456 64
khymics fields libil2cpp.so global-metadata.dat Namespace.Type
khymics eh-audit libil2cpp.so
khymics native-decompile libil2cpp.so global-metadata.dat script.json 0x123456 out.cs
khymics metadata-members global-metadata.dat Namespace.Type
khymics selfaudit libil2cpp.so global-metadata.dat script.json out Assembly-CSharp.dll auto
```

### Export options

- `--method-budget <seconds>` sets the per-method decompilation budget (default 300).
- `--strict-compile` exits with code 4 if any compilation error remains.
- `--no-project-files` emits only `.cs` files.
- `--block-scoped-namespaces` emits block-scoped namespaces for older Unity/C# compilers.
- `--allow-lossy-fixes` enables heuristic fallbacks; the default is safe-only.

## Output

An export directory contains:

- `.cs` sources grouped by assembly and namespace
- a `.csproj`/`.sln` project and IL2CPP stub references, unless `--no-project-files` is used
- diagnostic sidecars for method decompilation, CFG/structuring diagnostics, and facts
- `compile-errors.txt` when the compile audit finds issues

## Architecture notes

The frontend loads ELF and PE images, lifts target instructions to machine IR, and builds SSA. Semantic passes resolve metadata types, call ABIs, fields, managed objects, and control flow before the structurer produces C#-oriented structured statements. Emitters write the project files.

The target ABI is installed per analysis thread (`TargetAbiScope` / `set_current_target_abi`), including the Win64 variant for Windows x64 binaries. ARM32 uses AAPCS32, ARM64 uses AAPCS64, and x64 uses System V or Microsoft x64 depending on the image.

## Community and credits

- Telegram channel: https://t.me/+WmudnO0-xoNhMDQ8
- Telegram group: https://t.me/+QylrYL1GNsJiYjc0
- Report a bug: https://t.me/rodroidbugreporter_bot

Credits: Rodroid Mods.

## License

GPL-3.0-or-later (see `Cargo.toml` workspace metadata).
