import io

p = r"C:\Users\Achile\VsCodeProjects\khymics-rs\crates\khymics-pipeline\src\pipeline\default_semantic_analysis_stage.rs"
ls = io.open(p, encoding="utf-8").read().splitlines()
for c in [522, 1613, 1971, 2004, 2048, 2101, 2331, 2617, 2920, 3306, 3472, 3576, 3800, 3832]:
    print(f"== around {c}")
    for i in range(max(0, c - 4), min(len(ls), c + 5)):
        print(i + 1, ls[i])
