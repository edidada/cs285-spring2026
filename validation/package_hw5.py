"""Verify and package the original completed HW5 experiment outputs into submit.zip."""

import csv
import hashlib
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

SOURCE_SHA = "5f4ac7997ddc75d9324cc6915a75952fc9afe8ab"
RUN_FILES = {"agent.pt", "eval.csv", "flags.json", "log.pkl", "train.csv"}
ROOT_FILES = {"README.md", "pyproject.toml", "uv.lock"}

# (target_subpath, artifact_id, expected_name, run_id, head_sha, expected_final, expected_best)
BEST_ARTIFACTS = (
    (
        "q1/cube-single",
        16619383860,
        "cs285-hw5-training-sacbc-cube",
        48954437862,
        "18b920b1a9271b82b39dc4dbc3148243b2d7bc82",
        1.0,
        1.0,
    ),
    (
        "q1/antsoccer-arena",
        16628053337,
        "cs285-hw5-training-sacbc-soccer",
        48989377163,
        "05eeac4a6f0d6ab8ad15dad00fe2d124fe3d77d8",
        0.16,
        0.28,
    ),
    (
        "q2/cube-single",
        16692308240,
        "cs285-hw5-sweep-iql-cube-a10-segment-4",
        49070186263,
        "5f4ac7997ddc75d9324cc6915a75952fc9afe8ab",
        0.92,
        1.0,
    ),
    (
        "q2/antsoccer-arena",
        16664206691,
        "cs285-hw5-resumed-iql-soccer",
        49067882061,
        "a148c7e218b0f3275fd57fc43f66392b957bae39",
        0.08,
        0.20,
    ),
    (
        "q3/cube-single",
        16726223482,
        "cs285-hw5-sweep-fql-cube-a100-segment-4",
        49070186263,
        "5f4ac7997ddc75d9324cc6915a75952fc9afe8ab",
        0.96,
        1.0,
    ),
    (
        "q3/antsoccer-arena",
        16789594021,
        "cs285-hw5-sweep-fql-soccer-a10-segment-4",
        49070186263,
        "5f4ac7997ddc75d9324cc6915a75952fc9afe8ab",
        0.44,
        0.64,
    ),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def api_json(endpoint: str):
    return json.loads(subprocess.check_output(["gh", "api", endpoint]))


def add_file(output: ZipFile, path: str, data: bytes, entries: dict):
    require(path not in entries, f"Duplicate file: {path}")
    output.writestr(path, data)
    entries[path] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def add_source(output: ZipFile, entries: dict):
    subprocess.run(["git", "diff", "--exit-code", SOURCE_SHA, "HEAD", "--", "hw5"], check=True)
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "-z", SOURCE_SHA, "--", "hw5"]
    ).decode().split("\0")
    for path in filter(None, paths):
        relative = path.removeprefix("hw5/")
        if (relative.startswith("src/") and relative.endswith(".py")) or relative in ROOT_FILES:
            data = subprocess.check_output(["git", "show", f"{SOURCE_SHA}:{path}"])
            add_file(output, relative, data, entries)
    require(ROOT_FILES <= entries.keys(), "Missing root project files")
    for req_agent in (
        "src/agents/sacbc_agent.py",
        "src/agents/iql_agent.py",
        "src/agents/fql_agent.py",
    ):
        require(req_agent in entries, f"Missing required agent source: {req_agent}")


def find_run_members(archive: ZipFile) -> tuple[str, dict[str, str]]:
    by_parent: dict[str, dict[str, str]] = {}
    for name in archive.namelist():
        p = PurePosixPath(name)
        if p.name in RUN_FILES:
            parent = str(p.parent)
            by_parent.setdefault(parent, {})[p.name] = name
    complete = [(parent, m) for parent, m in by_parent.items() if set(m.keys()) == RUN_FILES]
    require(len(complete) == 1, f"Expected exactly 1 complete run directory, found {len(complete)}: {list(by_parent)}")
    return complete[0]


def verify_eval_csv(data: bytes, expected_final: float, expected_best: float, label: str):
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    require(len(rows) == 11, f"{label}: expected 11 evaluation points, got {len(rows)}")
    steps = [int(r["step"]) for r in rows]
    rates = [float(r["eval/success_rate"]) for r in rows]
    require(steps[0] == 0 and steps[-1] == 1_000_000, f"{label}: unexpected step bounds {steps[0]}..{steps[-1]}")
    require(abs(rates[-1] - expected_final) < 1e-9, f"{label}: final {rates[-1]} != {expected_final}")
    require(abs(max(rates) - expected_best) < 1e-9, f"{label}: best {max(rates)} != {expected_best}")
    return {"steps": steps, "rates": rates, "final_rate": rates[-1], "best_rate": max(rates)}


def add_experiment(output: ZipFile, entries: dict, scratch: Path, spec):
    target_sub, artifact_id, expected_name, run_id, head_sha, expected_final, expected_best = spec
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{artifact_id}"
    metadata = api_json(endpoint)
    require(
        metadata["workflow_run"]["id"] == run_id
        and metadata["workflow_run"]["head_sha"] == head_sha
        and metadata["name"] == expected_name
        and not metadata["expired"],
        f"Unexpected artifact identity: {artifact_id}",
    )
    path = scratch / f"{artifact_id}.zip"
    with path.open("wb") as file:
        subprocess.run(["gh", "api", f"{endpoint}/zip"], stdout=file, check=True)
    size, sha256 = path.stat().st_size, digest(path)
    require(
        size == metadata["size_in_bytes"] and f"sha256:{sha256}" == metadata["digest"],
        f"Download differs from API bytes or SHA256: {artifact_id}",
    )
    with ZipFile(path) as archive:
        require(archive.testzip() is None, f"Failed input ZIP CRC: {artifact_id}")
        source_dir, members = find_run_members(archive)
        eval_summary = verify_eval_csv(
            archive.read(members["eval.csv"]), expected_final, expected_best, target_sub
        )
        for name, member in sorted(members.items()):
            data = archive.read(member)
            require(data, f"Empty experiment file: {member}")
            add_file(output, f"exp/{target_sub}/{name}", data, entries)
    path.unlink()
    print(
        f"Verified {target_sub} | artifact {artifact_id} | {size} bytes | {sha256} | "
        f"final={eval_summary['final_rate']:.2f} best={eval_summary['best_rate']:.2f}",
        flush=True,
    )
    return {
        "target": f"exp/{target_sub}",
        "run_id": run_id,
        "source_sha": head_sha,
        "artifact_id": artifact_id,
        "artifact_name": expected_name,
        "bytes": size,
        "sha256": sha256,
        "outer_crc_pass": True,
        "source_directory": source_dir,
        "eval_summary": eval_summary,
    }


def main():
    delivery = Path("delivery")
    delivery.mkdir(exist_ok=True)
    submit = delivery / "submit.zip"
    entries: dict = {}
    with tempfile.TemporaryDirectory() as scratch, ZipFile(submit, "w", ZIP_DEFLATED) as output:
        add_source(output, entries)
        inputs = [add_experiment(output, entries, Path(scratch), spec) for spec in BEST_ARTIFACTS]

    require(submit.stat().st_size < 100_000_000, "submit.zip exceeds 100 MB limit")
    require(sum(path.startswith("exp/") for path in entries) == 30, "Expected 6 experiments * 5 files = 30 entries")
    with ZipFile(submit) as output:
        require(
            output.testzip() is None and set(output.namelist()) == entries.keys(),
            "Output submit.zip integrity check failed",
        )
        for path, expected in entries.items():
            data = output.read(path)
            require(
                len(data) == expected["size"] and hashlib.sha256(data).hexdigest() == expected["sha256"],
                f"Output entry differs from source: {path}",
            )

    provenance = {
        "package_commit": os.environ["GITHUB_SHA"],
        "source_commit": SOURCE_SHA,
        "input_artifacts": inputs,
        "submit": {
            "bytes": submit.stat().st_size,
            "sha256": digest(submit),
            "entry_count": len(entries),
            "entries": entries,
        },
    }
    (delivery / "verification.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(
        f"Verified submit.zip | {len(inputs)} experiments | {len(entries)} entries | "
        f"{submit.stat().st_size} bytes | {provenance['submit']['sha256']}"
    )


if __name__ == "__main__":
    main()
