"""Verify and package the original completed HW3 experiment outputs."""

import csv
import hashlib
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile


ORIGINAL_RUN = 48950441394
ORIGINAL_SHA = "7409bb58d558e5b4556b01a971ecd25ac3214038"
PACMAN_RUN = 49089540282
SOURCE_SHA = "a6280383d2c19120ecea41aa40a0e88bc77f679a"
RUN_FILES = {"agent.pt", "flags.json", "log.csv", "log.pkl"}
ROOT_FILES = {"README.md", "pyproject.toml", "uv.lock"}

# Artifact ID, file name suffix, and experiment directory prefix.
ORIGINAL_ARTIFACTS = (
    (16606736860, "cartpole", "CartPole-v1_dqn_sd1_"),
    (16607327373, "lunar", "LunarLander-v2_dqn_sd1_"),
    (16607675803, "lunar-target-250", "LunarLander-v2_dqn_target_250_sd1_"),
    (16606693925, "lunar-target-500", "LunarLander-v2_dqn_target_500_sd1_"),
    (16607133373, "lunar-target-2000", "LunarLander-v2_dqn_target_2000_sd1_"),
    (16607497384, "pendulum", "InvertedPendulum-v4_sac_sd1_"),
    (16607178244, "pendulum-auto", "InvertedPendulum-v4_sac_autotune_sd1_"),
    (16615807290, "cheetah", "HalfCheetah-v4_sac_sd1_"),
    (16618194549, "cheetah-auto", "HalfCheetah-v4_sac_autotune_sd1_"),
    (16611808468, "hopper", "Hopper-v4_sac_singleq_sd1_"),
    (16619389440, "hopper-clip", "Hopper-v4_sac_clipq_sd1_"),
)
# The fixed resume directory has no timestamp. Use the initial run's UTC start.
PACMAN_ARTIFACT = (16691703620, "pacman-segment-4", "MsPacman_dqn_sd1_20261213_041130")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def api_json(endpoint):
    return json.loads(subprocess.check_output(["gh", "api", endpoint]))


def add_file(output, path, data, entries):
    require(path not in entries, f"Duplicate file: {path}")
    output.writestr(path, data)
    entries[path] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def add_source(output, entries):
    subprocess.run(["git", "diff", "--exit-code", SOURCE_SHA, "HEAD", "--", "hw3"], check=True)
    paths = subprocess.check_output([
        "git", "ls-tree", "-r", "--name-only", "-z", SOURCE_SHA, "--", "hw3"
    ]).decode().split("\0")
    for path in filter(None, paths):
        relative = path.removeprefix("hw3/")
        if relative.startswith("src/") or relative in ROOT_FILES:
            data = subprocess.check_output(["git", "show", f"{SOURCE_SHA}:{path}"])
            add_file(output, relative, data, entries)
    require(ROOT_FILES <= entries.keys(), "Missing root project files")


def verify_pacman(archive):
    recovered = json.loads(archive.read("segment-4-audit.json"))
    require(recovered["checkpoint_status"] == "completed" and recovered["next_step"] == 1_000_000,
            "Pacman training did not complete its original budget")
    rows = csv.DictReader(io.StringIO(archive.read("experiment/log.csv").decode()))
    evaluations = [(int(row["step"]), float(row["Eval_AverageReturn"]))
                   for row in rows if row["Eval_AverageReturn"]]
    require(len(evaluations) == 100 and max(evaluations, key=lambda pair: pair[1]) == (840_000, 2615),
            "Pacman evaluation log differs from the completed run")


def add_experiment(output, entries, scratch, run, sha, specification):
    artifact_id, suffix, prefix = specification
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{artifact_id}"
    metadata = api_json(endpoint)
    require(metadata["workflow_run"]["id"] == run and metadata["workflow_run"]["head_sha"] == sha
            and metadata["name"] == f"cs285-hw3-{suffix}" and not metadata["expired"],
            f"Unexpected artifact identity: {artifact_id}")
    path = scratch / f"{artifact_id}.zip"
    with path.open("wb") as file:
        subprocess.run(["gh", "api", f"{endpoint}/zip"], stdout=file, check=True)
    size, sha256 = path.stat().st_size, digest(path)
    require(size == metadata["size_in_bytes"] and f"sha256:{sha256}" == metadata["digest"],
            f"Download differs from API bytes or SHA256: {artifact_id}")
    with ZipFile(path) as archive:
        require(archive.testzip() is None, f"Failed input ZIP CRC: {artifact_id}")
        if run == PACMAN_RUN:
            verify_pacman(archive)
            directory = prefix
            members = {name: f"experiment/{name}" for name in RUN_FILES}
        else:
            members = {}
            directories = set()
            for name in archive.namelist():
                parts = PurePosixPath(name).parts
                if (len(parts) == 4 and parts[:2] == ("hw3", "exp")
                        and parts[2].startswith(prefix) and parts[3] in RUN_FILES):
                    directories.add(parts[2])
                    require(parts[3] not in members, f"Duplicate experiment file: {name}")
                    members[parts[3]] = name
            require(len(directories) == 1 and members.keys() == RUN_FILES,
                    f"Incomplete experiment directory: {suffix}")
            directory = directories.pop()
        for name, member in sorted(members.items()):
            data = archive.read(member)
            require(data, f"Empty experiment file: {member}")
            add_file(output, f"exp/{directory}/{name}", data, entries)
    path.unlink()
    print(f"Verified {artifact_id} | {size} bytes | {sha256} | {directory}", flush=True)
    return {"run_id": run, "source_sha": sha, "artifact_id": artifact_id, "bytes": size,
            "sha256": sha256, "outer_crc_pass": True, "experiment_directory": directory}


def main():
    delivery = Path("delivery")
    delivery.mkdir(exist_ok=True)
    submit = delivery / "submit.zip"
    entries = {}
    with tempfile.TemporaryDirectory() as scratch, ZipFile(submit, "w", ZIP_DEFLATED) as output:
        add_source(output, entries)
        inputs = [add_experiment(output, entries, Path(scratch), ORIGINAL_RUN, ORIGINAL_SHA, spec)
                  for spec in ORIGINAL_ARTIFACTS]
        inputs.append(add_experiment(output, entries, Path(scratch), PACMAN_RUN, SOURCE_SHA, PACMAN_ARTIFACT))

    require(submit.stat().st_size < 100_000_000, "submit.zip is above the assignment size limit")
    require(sum(path.startswith("exp/") for path in entries) == 48, "Expected 12 complete experiments")
    with ZipFile(submit) as output:
        require(output.testzip() is None and set(output.namelist()) == entries.keys(),
                "Output integrity check failed")
        for path, expected in entries.items():
            data = output.read(path)
            require(len(data) == expected["size"] and hashlib.sha256(data).hexdigest() == expected["sha256"],
                    f"Output differs from source: {path}")

    provenance = {
        "package_commit": os.environ["GITHUB_SHA"],
        "source_commit": SOURCE_SHA,
        "input_artifacts": inputs,
        "submit": {"bytes": submit.stat().st_size, "sha256": digest(submit), "entries": entries},
    }
    (delivery / "verification.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Verified submit.zip | {len(inputs)} experiments | {len(entries)} entries | "
          f"{submit.stat().st_size} bytes | {provenance['submit']['sha256']}")


if __name__ == "__main__":
    main()
