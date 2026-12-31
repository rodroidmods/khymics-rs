//! Port of `Khymics.Decompiler/Emit/IntrinsicSupportSource.cs` (40 lines).
//!
//! The C# `Source` is a raw string literal (`""" … """`); the content below is
//! that string verbatim (the 8-space raw-string prefix stripped, trailing
//! newline before the closing delimiter kept). Consumer:
//! `csharp_emitter.rs` (`IntrinsicSupportSource::SOURCE.to_string()`).

pub struct IntrinsicSupportSource;

impl IntrinsicSupportSource {
    pub const SOURCE: &str = r##"using System;

internal static class Il2CppIntrinsics
{
    public static T Unknown<T>(string reason, ulong address = 0) =>
        throw new NotSupportedException($"未知 IL2CPP 语义 @0x{address:X}: {reason}");

    public static T Invoke<T>(string name, params object[] arguments) =>
        throw new NotSupportedException($"尚未实现 IL2CPP intrinsic: {name}");

    public static void InvokeVoid(string name, params object[] arguments) =>
        throw new NotSupportedException($"尚未实现 IL2CPP intrinsic: {name}");

    public static T CallUnknown<T>(string name, params object[] arguments) =>
        throw new NotSupportedException($"未知原生调用: {name}");

    public static T Binary<T>(string operation, object left, object right) =>
        throw new NotSupportedException($"未知二元运算: {operation}");

    public static T Unary<T>(string operation, object operand) =>
        throw new NotSupportedException($"未知一元运算: {operation}");

    // il2cpp 里对象引用就是一个 64 位指针，而 C# 没有"把整数重新解释成引用"的
    // 写法。用这两个函数显式标出这一步，比 (T)(object)someLong 那种装箱假象诚实：
    // 那种写法编得过，一跑就炸，还会让人以为类型已经恢复。
    public static T FromPointer<T>(long pointer) =>
        throw new NotSupportedException(
            $"需要把原生指针 0x{pointer:X} 重新解释为 {typeof(T)}；类型未在反编译中恢复。");

    public static long ToPointer(object reference) =>
        throw new NotSupportedException("需要把托管引用重新解释为原生指针；类型未在反编译中恢复。");
}
"##;

    pub fn source() -> String {
        Self::SOURCE.to_string()
    }
}
