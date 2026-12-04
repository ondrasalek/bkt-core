//! Static check: no floating-point type anywhere in `src/` (comments excluded).

use std::path::Path;

fn scan(dir: &Path, hits: &mut Vec<String>, files: &mut usize) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            scan(&p, hits, files);
        } else if p.extension().is_some_and(|e| e == "rs") {
            *files += 1;
            let src = std::fs::read_to_string(&p).unwrap();
            for (i, line) in src.lines().enumerate() {
                let code = line.split("//").next().unwrap();
                if code.contains("f32") || code.contains("f64") {
                    hits.push(format!("{}:{}: {line}", p.display(), i + 1));
                }
            }
        }
    }
}

#[test]
fn no_float_types_in_src() {
    let (mut hits, mut files) = (Vec::new(), 0);
    scan(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut hits,
        &mut files,
    );
    assert!(files >= 7, "scanned only {files} files");
    assert!(hits.is_empty(), "float types found:\n{}", hits.join("\n"));
}
