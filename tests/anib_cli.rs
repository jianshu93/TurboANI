use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn anib(threads: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_anib"));
    cmd.args(["--threads", threads, "--hits", "1", "--no-progress"]);
    cmd
}

fn run(cmd: &mut Command) {
    let output = cmd.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn make_genomes(dir: &Path) -> [PathBuf; 3] {
    let mut state = 17u32;
    let sequence: String = (0..2_000)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            char::from(b"ACGT"[(state >> 30) as usize])
        })
        .collect();
    ["a.fna", "b.fna", "c.fna"].map(|name| {
        let path = dir.join(name);
        fs::write(&path, format!(">{name}\n{sequence}\n")).unwrap();
        path
    })
}

#[test]
fn anib_single_pair_and_list_modes() {
    let dir = tempfile::tempdir().unwrap();
    let [a, b, c] = make_genomes(dir.path());
    let pair = dir.path().join("pair.tsv");
    run(anib("2")
        .arg("-q")
        .arg(&a)
        .arg("-r")
        .arg(&b)
        .arg("-o")
        .arg(&pair));
    let pair = fs::read_to_string(pair).unwrap();
    let row = pair.trim_end().split('\t').collect::<Vec<_>>();
    assert_eq!(&row[2..], &["100.00", "0.00", "5", "5"]);

    let list = dir.path().join("genomes.txt");
    fs::write(
        &list,
        format!("{}\n{}\n{}\n", a.display(), b.display(), c.display()),
    )
    .unwrap();
    let triangle = dir.path().join("triangle.tsv");
    run(anib("2").arg("--ql").arg(&list).arg("-o").arg(&triangle));
    let triangle = fs::read_to_string(triangle).unwrap();
    assert!(triangle.starts_with(&pair));
    assert_eq!(triangle.lines().count(), 3);

    let serial = dir.path().join("triangle_one_thread.tsv");
    run(anib("1").arg("--ql").arg(&list).arg("-o").arg(&serial));
    assert_eq!(fs::read(serial).unwrap(), triangle.as_bytes());

    let full = dir.path().join("full.tsv");
    run(anib("2")
        .arg("--ql")
        .arg(&list)
        .arg("--rl")
        .arg(&list)
        .arg("-o")
        .arg(&full));
    let full = fs::read_to_string(full).unwrap();
    assert_eq!(full.lines().count(), 9);
    assert!(
        triangle
            .lines()
            .all(|row| full.lines().any(|line| line == row))
    );
}

#[cfg(feature = "visual")]
#[test]
fn anib_writes_single_pair_visualization() {
    let dir = tempfile::tempdir().unwrap();
    let [a, b, _] = make_genomes(dir.path());
    let stem = dir.path().join("anib");
    run(anib("2")
        .arg("-q")
        .arg(a)
        .arg("-r")
        .arg(b)
        .arg("-o")
        .arg(stem.with_extension("tsv"))
        .arg("--visualize")
        .arg(stem.with_extension("pdf")));
    for suffix in ["pdf", "map.pdf", "identity.pdf", "conserved.pdf"] {
        assert!(
            fs::read(stem.with_extension(suffix))
                .unwrap()
                .starts_with(b"%PDF-")
        );
    }
    for suffix in ["map", "blast.tsv"] {
        let table = fs::read_to_string(stem.with_extension(suffix)).unwrap();
        assert_eq!(table.lines().count(), 6);
    }
}
